"""Run all of Step 2: tune, compare, build intervals, and check them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from home_pricing_lab.king_county import split_by_date
from home_pricing_lab.value_model import (
    PricePerSqft,
    SpreadModel,
    ValueModel,
    accuracy,
    bootstrap_difference,
    coverage_table,
    fixed_intervals,
    is_covered,
    make_boosting,
    make_ridge,
    refreshed_intervals,
    tune,
)

BASELINE = "Price per sqft by zipcode"
RIDGE = "Ridge regression"
BOOSTING = "Gradient boosting"


@dataclass(frozen=True)
class Step2Results:
    sizes: dict[str, int]
    tuning: pd.DataFrame
    chosen: dict[str, Any]
    accuracy: pd.DataFrame
    boosting_minus_ridge: dict[str, float]
    coverage: pd.DataFrame
    coverage_by_price: pd.DataFrame
    test_predictions: pd.DataFrame


def load_settings(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def run_step2(sales: pd.DataFrame, settings: dict[str, Any]) -> Step2Results:
    """Everything from the clean sales table to the final tables."""
    split, tuning, band = settings["split"], settings["tuning"], settings["intervals"]
    seed, folds, levels = settings["seed"], tuning["fold_starts"], band["levels"]
    train, calibration, test = split_by_date(sales, split["calibration_start"], split["test_start"])

    # 1. Choose the settings of each model inside the training period.
    ridge_grid = [{"alpha": alpha} for alpha in tuning["ridge_alphas"]]
    boosting_grid = [{**setting, "seed": seed} for setting in tuning["boosting_grid"]]
    ridge_best, ridge_scores, ridge_errors = tune(make_ridge, ridge_grid, train, folds)
    boost_best, boost_scores, boost_errors = tune(make_boosting, boosting_grid, train, folds)
    scores = pd.concat(
        [ridge_scores.assign(model=RIDGE), boost_scores.assign(model=BOOSTING)],
        ignore_index=True,
    )[["model", "setting", "cv_rmse_log"]]

    # 2. Fit each model on the whole training period and predict later sales.
    models: dict[str, ValueModel] = {
        BASELINE: PricePerSqft().fit(train),
        RIDGE: make_ridge(**ridge_best).fit(train),
        BOOSTING: make_boosting(**boost_best).fit(train),
    }
    predicted = {name: model.predict(test) for name, model in models.items()}
    actual = test["log_price"].to_numpy()

    # 3. The model with the lower training-period error goes on to the intervals.
    boosting_wins = boost_scores["cv_rmse_log"].min() <= ridge_scores["cv_rmse_log"].min()
    winner = BOOSTING if boosting_wins else RIDGE
    errors = boost_errors if boosting_wins else ridge_errors
    spread = SpreadModel().fit(train, errors, seed)

    later = pd.concat([calibration, test])
    later = later.assign(prediction=models[winner].predict(later), spread=spread.predict(later))
    recent, new = later.loc[calibration.index], later.loc[test.index]
    fixed = fixed_intervals(recent, new, levels)
    refreshed = refreshed_intervals(
        later, split["test_start"], levels, band["window_days"], band["report_lag_days"]
    )
    predicted[f"{winner}, weekly refresh"] = refreshed["prediction"].to_numpy()

    # 4. Check the intervals: overall, and for cheap and expensive homes.
    methods = {"Never updated": fixed, "Weekly refresh": refreshed}
    coverage = pd.concat(
        [
            coverage_table(new["log_price"], intervals, levels).assign(method=name)
            for name, intervals in methods.items()
        ],
        ignore_index=True,
    )[["method", "promised", "actual", "standard_error", "median_width_pct"]]
    group = pd.qcut(refreshed["prediction"], 4, labels=["Lowest", "Second", "Third", "Highest"])
    by_price = (
        pd.DataFrame({"covered": is_covered(new["log_price"], refreshed, 0.9), "group": group})
        .groupby("group", observed=True)["covered"]
        .agg(homes="size", actual_at_90="mean")
        .reset_index()
    )

    return Step2Results(
        sizes={"train": len(train), "calibration": len(calibration), "test": len(test)},
        tuning=scores,
        chosen={RIDGE: ridge_best, BOOSTING: boost_best, "winner": winner},
        accuracy=pd.DataFrame(
            [{"model": name, **accuracy(actual, values)} for name, values in predicted.items()]
        ),
        boosting_minus_ridge=bootstrap_difference(
            actual, predicted[BOOSTING], predicted[RIDGE], seed
        ),
        coverage=coverage,
        coverage_by_price=by_price,
        test_predictions=new[["date", "log_price"]].assign(
            fixed=fixed["prediction"],
            refreshed=refreshed["prediction"],
            level_shift=refreshed["level_shift"],
            refresh_date=refreshed["refresh_date"],
        ),
    )


def weekly_errors(predictions: pd.DataFrame, seed: int, n_draws: int = 1000) -> pd.DataFrame:
    """Median percent error in each test week, with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    rows = []
    for week, homes in predictions.groupby("refresh_date"):
        for method, column in {"Never updated": "fixed", "Weekly refresh": "refreshed"}.items():
            error = (np.exp(homes[column] - homes["log_price"]) - 1).to_numpy()
            draws = np.median(rng.choice(error, (n_draws, len(error))), axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
            rows.append(
                {
                    "week_of": week,
                    "method": method,
                    "homes": len(error),
                    "median_pct_error": float(np.median(error)),
                    "low": float(low),
                    "high": float(high),
                }
            )
    return pd.DataFrame(rows)
