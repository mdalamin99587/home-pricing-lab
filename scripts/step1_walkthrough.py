"""Step 1 walkthrough. Run it one cell at a time in VS Code.

Click "Run Cell" above each "# %%" line, or press Shift+Enter.
Lines that start with "Stata:" show the Stata command that does the same thing.
"""

# %% 1. Load the true parameters
from pathlib import Path

import numpy as np
import pandas as pd

from home_pricing_lab.config import load_config
from home_pricing_lab.simulate import simulate_market

PROJECT = Path(__file__).resolve().parents[1]
config = load_config(PROJECT / "config" / "simulation.yaml")
print("True price elasticity:", config.demand.price_elasticity)

# %% 2. Run the simulation
# Stata: set seed 20261231
market = simulate_market(config)
listings = market.listings  # one row per home
weekly = market.weekly  # one row per home per week
truth = market.truth_homes  # the answer key, never used for estimation

# %% 3. Look at the homes
# Stata: list in 1/5
print(listings.head().to_string())
# Stata: summarize first_list_price weeks_on_market sold
print(listings[["first_list_price", "weeks_on_market", "sold"]].describe().round(2).to_string())

# %% 4. Follow one home from week to week
# Stata: list if home_id == 7
one_home = weekly[weekly["home_id"] == 7]
print(one_home.round(0).to_string(index=False))

# %% 5. Join the answer key and build two price ratios
# Stata: merge 1:1 home_id using truth
week1 = (
    weekly[weekly["week_on_market"] == 1]
    .merge(listings[["home_id", "predicted_value"]], on="home_id", validate="one_to_one")
    .merge(truth, on="home_id", validate="one_to_one")
)
# What an analyst can compute: price relative to the predicted value.
week1["price_vs_predicted"] = week1["list_price"] / week1["predicted_value"]
# What buyers respond to: price relative to the true value, with hidden quality inside.
week1["price_vs_true"] = week1["list_price"] / week1["true_value"]

# %% 6. See the endogeneity problem
# Better hidden quality goes together with a higher list price.
# Stata: correlate hidden_quality ln_price_vs_predicted
corr = np.corrcoef(week1["hidden_quality"], np.log(week1["price_vs_predicted"]))[0, 1]
print(f"Correlation of hidden quality and list price premium: {corr:.2f}")

# %% 7. Compare the two demand curves
# Stata: xtile group = price_vs_true, nq(5)
#        table group, statistic(mean price_vs_true sold)
for ratio in ["price_vs_predicted", "price_vs_true"]:
    group = pd.qcut(week1[ratio], 5, labels=[1, 2, 3, 4, 5])
    table = week1.groupby(group, observed=True).agg(
        average_ratio=(ratio, "mean"), sold_in_week_1=("sold", "mean")
    )
    print(f"\nHomes in 5 equal groups by {ratio}, low to high (SIMULATED)")
    print(table.round(3).to_string())
