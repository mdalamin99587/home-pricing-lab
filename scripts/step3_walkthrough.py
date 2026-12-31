"""Step 3 walkthrough. Run it one cell at a time in VS Code (Shift+Enter).

Question: if the list price goes up by 1%, by what percent do offers fall?
The data are SIMULATED, so we know the right answer: -15.
"""

# %% 1. Build the table that an analyst can see
from pathlib import Path

import numpy as np

from home_pricing_lab.config import load_config
from home_pricing_lab.demand import demand_table, double_ml, poisson_estimate, structural_model
from home_pricing_lab.simulate import simulate_market

PROJECT = Path(__file__).resolve().parents[1]
config = load_config(PROJECT / "config" / "simulation.yaml")
market = simulate_market(config)
data = demand_table(market)
week1 = data[data["week_on_market"] == 1]
print("True elasticity:", config.demand.price_elasticity)
print(week1[["log_price", "offers", "zone", "analyst_id"]].head().to_string())

# %% 2. The naive answer
# Stata: poisson offers log_price if week == 1, vce(robust)
naive = poisson_estimate(week1, with_controls=False)
print(f"Naive: {naive.elasticity:.1f}  (95% interval {naive.low:.1f} to {naive.high:.1f})")

# %% 3. Why it is wrong: hidden quality raises the price AND brings more buyers
# Only a simulation lets us look at hidden quality. We look, but no estimator uses it.
truth = market.truth_homes.set_index("home_id")["hidden_quality"]
quality = week1["home_id"].map(truth)
print(
    "Correlation of price and hidden quality:",
    round(np.corrcoef(week1["log_price"], quality)[0, 1], 2),
)

# %% 4. Double ML removes what we can see. It cannot remove what we cannot see.
result = double_ml(week1, n_folds=5, seed=1)
print(f"Double ML: {result.plain.elasticity:.1f}")

# %% 5. Add the instrument: which analyst set the price, decided by chance
# Stata: ivpoisson gmm offers i.zone c.log_size##c.log_size (log_price = i.analyst_id)
iv = result.with_instrument
print(f"First stage F: {result.first_stage_f:.0f}")
print(f"Double ML + IV: {iv.elasticity:.1f}  (95% interval {iv.low:.1f} to {iv.high:.1f})")

# %% 6. The structural model uses every week and all price cuts
# Stata: regress log_first_price i.zone c.log_size##c.log_size i.analyst_id if week == 1
#        predict v, residuals
#        mepoisson offers log_price v i.zone c.log_size##c.log_size cos sin || home_id:
structural = structural_model(data)
best = structural.estimate
print(f"Structural: {best.elasticity:.1f}  (95% interval {best.low:.1f} to {best.high:.1f})")

# %% 7. The extra gain: the analyst's price tells us something about hidden quality
model = structural.model
mean, sd = model.beliefs_about_quality(0.05)
_, sd_before = model.beliefs_about_quality(None)
print(f"The analyst asks 5% more than usual. Our best guess of quality moves by {mean:+.1%}.")
print(f"Our uncertainty falls from {sd_before:.1%} to {sd:.1%}.")
