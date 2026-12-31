"""Run Step 5: plan the A/B test, simulate it, and check it against the truth.

Control: homes are priced by analysts, as today.
Treatment: homes are priced by the optimizer of Step 4.
Outcome: profit per home in dollars.

ALL DATA USED HERE ARE SIMULATED.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from home_pricing_lab.config import SimulationConfig
from home_pricing_lab.demand import TYPICAL_SQFT, DemandModel
from home_pricing_lab.experiment import (
    Effect,
    assign,
    cuped,
    difference_in_means,
    effect_by_group,
    equal_effects_p_value,
    holm,
    homes_needed,
    sample_ratio_p_value,
)
from home_pricing_lab.optimizer import OptimizerSettings, PricePolicy, realized_profit
from home_pricing_lab.simulate import SimulatedMarket, add_outcomes, simulate_weeks
from home_pricing_lab.step4 import NewHomes, average_outcomes, draw_new_homes

logger = logging.getLogger(__name__)


class ProfitForecast:
    """Predict profit from what is known BEFORE the test. This is the CUPED covariate.

    It learns from past homes that the analysts priced. The analyst proposes a price for
    every home before assignment, so that price may be used too.
    """

    def __init__(self, model: DemandModel, seed: int) -> None:
        self.model, self.seed = model, seed

    def features(self, listings: pd.DataFrame) -> pd.DataFrame:
        predicted = listings["predicted_value"].to_numpy()
        return pd.DataFrame(
            {
                "zone": listings["zone"].map(
                    {zone: i for i, zone in enumerate(sorted(self.model.zone_effects))}
                ),
                "log_size": np.log(listings["sqft"] / TYPICAL_SQFT),
                "list_week": listings["list_week"],
                "log_predicted_value": np.log(predicted),
                "log_proposed_price": np.log(listings["first_list_price"] / predicted),
                "analyst_style": listings["analyst_id"].map(self.model.analyst_styles),
            },
            index=listings.index,
        )

    def _regressor(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=100,
            early_stopping=False,
            random_state=self.seed,
        )

    def fit(self, listings: pd.DataFrame, profit: np.ndarray) -> ProfitForecast:
        x = self.features(listings)
        folds = KFold(5, shuffle=True, random_state=self.seed)
        held_out = cross_val_predict(self._regressor(), x, profit, cv=folds)
        self.r_squared_ = float(np.corrcoef(held_out, profit)[0, 1] ** 2)
        self.regressor_ = self._regressor().fit(x, profit)
        return self

    def predict(self, listings: pd.DataFrame) -> np.ndarray:
        return self.regressor_.predict(self.features(listings))


@dataclass(frozen=True)
class TestPlan:
    __test__ = False  # not a pytest class

    past_sd: float
    r_squared: float
    homes_without_cuped: int
    homes_with_cuped: int


@dataclass(frozen=True)
class Step5Results:
    plan: TestPlan
    homes_in_test: int
    sample_ratio_p: float
    estimates: pd.DataFrame
    true_effect: float
    groups: pd.DataFrame
    equal_effects: dict[str, float]
    repeated: dict[str, float]


def plan_test(past_profit: np.ndarray, r_squared: float, design: dict[str, Any]) -> TestPlan:
    sd = float(past_profit.std(ddof=1))
    sizes = [
        homes_needed(
            sd,
            design["smallest_effect"],
            design["significance"],
            design["power"],
            design["treated_share"],
            r2,
        )
        for r2 in (0.0, r_squared)
    ]
    return TestPlan(sd, r_squared, sizes[0], sizes[1])


def run_test(
    homes: NewHomes,
    treated: np.ndarray,
    price_plan: np.ndarray,
    config: SimulationConfig,
    settings: OptimizerSettings,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sell every home once. Treated homes follow the optimizer, the others the analysts."""
    profit = np.empty(len(treated))
    for group, use_plan in ((treated, True), (~treated, False)):
        listings = homes.listings[group].reset_index(drop=True)
        value = homes.true_value[group]
        weekly = simulate_weeks(
            listings, value, config, rng, price_plan[group] if use_plan else None
        )
        profit[group] = realized_profit(
            add_outcomes(listings, weekly, config), value, settings.economics
        )
    return profit


def group_columns(listings: pd.DataFrame, model: DemandModel) -> dict[str, pd.Series]:
    """The two questions about groups, written down before the test."""
    style = listings["analyst_id"].map(model.analyst_styles)
    return {
        "Analyst's usual pricing": pd.Series(
            pd.qcut(style, 3, labels=["Low", "Middle", "High"]), index=listings.index
        ),
        "Zone": listings["zone"].astype("category"),
    }


def check_with_repeated_tests(
    forecast: ProfitForecast,
    config: SimulationConfig,
    settings: OptimizerSettings,
    analyst_styles: np.ndarray,
    n_homes: int,
    design: dict[str, Any],
    repeats: int,
    seed: int,
) -> dict[str, float]:
    """Run many tests in which BOTH groups are priced by the analysts, so the effect is zero.

    The share of false alarms should be near 5%. Then we add the smallest effect of interest
    to the treated homes. The share of tests that find it should be near the planned power.
    """
    found = {"false_alarms_raw": 0, "false_alarms_cuped": 0, "power_raw": 0, "power_cuped": 0}
    for repeat in range(repeats):
        homes = draw_new_homes(config, analyst_styles, n_homes, seed * 100_000 + repeat)
        rng = np.random.default_rng([seed, repeat])
        treated = assign(n_homes, design["treated_share"], rng)
        weekly = simulate_weeks(homes.listings, homes.true_value, config, rng)
        profit = realized_profit(
            add_outcomes(homes.listings, weekly, config), homes.true_value, settings.economics
        )
        covariate = forecast.predict(homes.listings)
        for shift, name in ((0.0, "false_alarms"), (float(design["smallest_effect"]), "power")):
            outcome = profit + shift * treated
            raw = difference_in_means(outcome, treated)
            adjusted = difference_in_means(cuped(outcome, covariate, treated), treated)
            found[f"{name}_raw"] += raw.p_value < design["significance"]
            found[f"{name}_cuped"] += adjusted.p_value < design["significance"]
    return {name: count / repeats for name, count in found.items()}


def run_step5(
    market: SimulatedMarket,
    model: DemandModel,
    config: SimulationConfig,
    settings: OptimizerSettings,
    experiment: dict[str, Any],
) -> Step5Results:
    design, checks, seed = experiment["design"], experiment["checks"], experiment["seed"]
    analyst_styles = market.truth_analysts["analyst_style"].to_numpy()

    # 1. Plan the test with past data only.
    past_profit = realized_profit(
        market.listings, market.truth_homes["true_value"].to_numpy(), settings.economics
    )
    forecast = ProfitForecast(model, seed).fit(market.listings, past_profit)
    plan = plan_test(past_profit, forecast.r_squared_, design)
    logger.info("homes needed: %d, with CUPED %d", plan.homes_without_cuped, plan.homes_with_cuped)

    # 2. Run it. We use the larger size, because group effects need more homes.
    n = plan.homes_without_cuped
    homes = draw_new_homes(config, analyst_styles, n, seed)
    rng = np.random.default_rng([seed, 1])
    treated = assign(n, design["treated_share"], rng)
    covariate = forecast.predict(homes.listings)  # fixed before any home is sold
    price_plan = PricePolicy(model, settings).plan(homes.listings)
    profit = run_test(homes, treated, price_plan, config, settings, rng)

    # 3. Average effect, without and with CUPED.
    adjusted = cuped(profit, covariate, treated)
    effects: dict[str, Effect] = {
        "Difference in means": difference_in_means(profit, treated),
        "With CUPED": difference_in_means(adjusted, treated),
    }
    estimates = pd.DataFrame(
        [
            {
                "method": name,
                "effect": e.effect,
                "standard_error": e.standard_error,
                "low": e.low,
                "high": e.high,
                "p_value": e.p_value,
            }
            for name, e in effects.items()
        ]
    )

    # 4. The true effect of each home, which only a simulation can show.
    logger.info("computing the true effects with %d repeats", checks["truth_repeats"])
    by_arm = [
        average_outcomes(homes, prices, config, settings, checks["truth_repeats"], seed + arm)
        for arm, prices in enumerate((None, price_plan))
    ]
    true_effect = (by_arm[1]["profit"] - by_arm[0]["profit"]).to_numpy()

    # 5. Effects by group.
    tables, p_values = [], {}
    for question, group in group_columns(homes.listings, model).items():
        table = effect_by_group(adjusted, treated, group)
        p_values[question] = equal_effects_p_value(table)
        truth = pd.Series(true_effect).groupby(group.to_numpy(), observed=True).mean()
        table["true_effect"] = table["group"].map(truth).astype(float)
        tables.append(table.assign(question=question))

    return Step5Results(
        plan=plan,
        homes_in_test=n,
        sample_ratio_p=sample_ratio_p_value(treated, design["treated_share"]),
        estimates=estimates,
        true_effect=float(true_effect.mean()),
        groups=pd.concat(tables, ignore_index=True),
        equal_effects=holm(p_values),
        repeated=check_with_repeated_tests(
            forecast,
            config,
            settings,
            analyst_styles,
            plan.homes_with_cuped,
            design,
            checks["repeated_tests"],
            seed + 7,
        ),
    )
