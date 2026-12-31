"""Step 2 walkthrough. Run it one cell at a time in VS Code (Shift+Enter).

Run scripts/run_step2.py once before this, so that the data are on your computer.
Lines that start with "Stata:" show a Stata command that does the same or nearly the same.
"""

# %% 1. Load the real sales
from pathlib import Path

import numpy as np

from home_pricing_lab.king_county import add_features, clean_sales, load_sales, split_by_date
from home_pricing_lab.step2 import load_settings
from home_pricing_lab.value_model import (
    PricePerSqft,
    accuracy,
    conformal_quantile,
    known_sales,
    make_boosting,
    make_ridge,
)

PROJECT = Path(__file__).resolve().parents[1]
settings = load_settings(PROJECT / "config" / "value_model.yaml")
raw = load_sales(PROJECT / "data" / "real" / "kc_house_data.csv")
# Stata: summarize price sqft_living bedrooms
print(raw[["price", "sqft_living", "bedrooms"]].describe().round(0).to_string())

# %% 2. Drop records that cannot be right, and make the features
# Stata: drop if bedrooms == 0 | bathrooms == 0
#        generate log_price = ln(price)
clean, dropped = clean_sales(raw, settings["data"]["min_sqft_per_bedroom"])
sales = add_features(clean)
print("Dropped:", dropped)

# %% 3. Split by date: learn from the past, test on the future
train, calibration, test = split_by_date(sales, "2015-02-01", "2015-04-01")
print("Train, calibration, test:", len(train), len(calibration), len(test))

# %% 4. Three models, from simple to flexible
# Stata: elasticnet linear log_price ..., alpha(0)    (alpha(0) is ridge in Stata)
#        Our "alpha" is the size of the penalty. Stata calls that lambda.
models = {
    "Price per sqft": PricePerSqft().fit(train),
    "Ridge": make_ridge(alpha=0.01).fit(train),
    "Boosting": make_boosting(learning_rate=0.05, max_iter=600, max_leaf_nodes=31).fit(train),
}
for name, model in models.items():
    report = accuracy(test["log_price"], model.predict(test))
    print(f"{name:15s} median absolute error {report['median_abs_pct_error']:.1%}")

# %% 5. See the market move: the error by month
# A positive error means that the home sold for MORE than predicted.
# Stata: table month, statistic(median error)
later = sales[sales["date"] >= "2015-02-01"].copy()
later["prediction"] = models["Boosting"].predict(later)
later["error"] = later["log_price"] - later["prediction"]
print(later.groupby(later["date"].dt.to_period("M"))["error"].median().round(3).to_string())

# %% 6. A prediction interval by hand, for homes that sell in the week of April 1
# Use only sales that are recent and already reported on April 1.
april_1 = later["date"].min().replace(month=4, day=1)
recent = later[known_sales(later["date"], april_1, window_days=28, report_lag_days=7)]
shift = recent["error"].median()  # how far the market has moved
width = conformal_quantile(np.abs(recent["error"] - shift), level=0.90)
print(f"{len(recent)} recent sales. Shift: {shift:.3f}. Half width: {width:.3f}")

# %% 7. Does the interval keep its promise?
week = later[(later["date"] >= "2015-04-01") & (later["date"] < "2015-04-08")]
inside = np.abs(week["error"] - shift) <= width
print(f"Promised 90%. Actual: {inside.mean():.1%} of {len(week)} homes.")
