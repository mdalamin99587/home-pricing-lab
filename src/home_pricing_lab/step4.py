"""Run Step 4: compare pricing policies and test how sensitive the answer is."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from home_pricing_lab.config import SimulationConfig
from home_pricing_lab.demand import DemandModel
from home_pricing_lab.optimizer import (
    Home,
    OptimizerSettings,
    PricePolicy,
    Problem,
    evaluate_plan,
    make_problem,
    optimize_plan,
    realized_profit,
)
from home_pricing_lab.simulate import add_outcomes, simulate_homes, simulate_weeks

logger = logging.getLogger(__name__)

ANALYSTS = "Analysts"
NAIVE = "Optimizer, naive elasticity"
NO_SIGNAL = "Optimizer, structural model"
ONE_PRICE = "Optimizer, structural model and analyst price, no cuts"
FULL = "Optimizer, structural model and analyst price"
TRUTH = "Optimizer that knows the true parameters"


@dataclass(frozen=True)
class NewHomes:
    """Homes that no model has seen, priced by the same analysts."""

    listings: pd.DataFrame
    true_value: np.ndarray


def draw_new_homes(
    config: SimulationConfig, analyst_styles: np.ndarray, n_homes: int, seed: int
) -> NewHomes:
    rng = np.random.default_rng(seed)
    listings, truth, _ = simulate_homes(replace(config, n_homes=n_homes), rng, analyst_styles)
    return NewHomes(listings, truth["true_value"].to_numpy())


def average_outcomes(
    homes: NewHomes,
    plan: np.ndarray | None,
    config: SimulationConfig,
    settings: OptimizerSettings,
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Sell the same homes many times in the TRUE market and average the result per home."""
    profit, weeks, sold = [], [], []
    for repeat in range(repeats):
        rng = np.random.default_rng([seed, repeat])
        weekly = simulate_weeks(homes.listings, homes.true_value, config, rng, plan)
        outcome = add_outcomes(homes.listings, weekly, config)
        profit.append(realized_profit(outcome, homes.true_value, settings.economics))
        weeks.append(outcome["weeks_on_market"].to_numpy())
        sold.append(outcome["sold"].to_numpy())
    return pd.DataFrame(
        {
            "profit": np.mean(profit, axis=0),
            "profit_one_draw": profit[0],
            "weeks": np.mean(weeks, axis=0),
            "sold": np.mean(sold, axis=0),
        }
    )


def compare_policies(
    homes: NewHomes,
    models: dict[str, DemandModel],
    config: SimulationConfig,
    settings: OptimizerSettings,
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Average profit per home of each way to set prices, in the true simulated market."""
    policies = {
        NAIVE: PricePolicy(models["naive"], settings, use_analyst_price=False),
        NO_SIGNAL: PricePolicy(models["structural"], settings, use_analyst_price=False),
        ONE_PRICE: PricePolicy(models["structural"], settings, allow_cuts=False),
        FULL: PricePolicy(models["structural"], settings),
        TRUTH: PricePolicy(models["truth"], settings),
    }
    plans: dict[str, np.ndarray | None] = {ANALYSTS: None}
    for name, policy in policies.items():
        logger.info("pricing %d homes: %s", len(homes.listings), name)
        plans[name] = policy.plan(homes.listings)
    outcomes = {
        name: average_outcomes(homes, plan, config, settings, repeats, seed)
        for name, plan in plans.items()
    }
    predicted = homes.listings["predicted_value"].to_numpy()
    rows = []
    for name, outcome in outcomes.items():
        plan = plans[name]
        first = homes.listings["first_list_price"].to_numpy() if plan is None else plan[:, 0]
        gain = outcome["profit"] - outcomes[ANALYSTS]["profit"]
        rows.append(
            {
                "policy": name,
                "first_price_to_predicted": float(np.mean(first / predicted)),
                "profit_per_home": outcome["profit"].mean(),
                "gain_over_analysts": gain.mean(),
                "gain_standard_error": gain.std() / np.sqrt(len(gain)),
                "profit_sd": outcome["profit_one_draw"].std(),
                "average_weeks": outcome["weeks"].mean(),
                "share_unsold": 1 - outcome["sold"].mean(),
            }
        )
    return pd.DataFrame(rows)


def sensitivity(home: Home, model: DemandModel, settings: OptimizerSettings) -> pd.DataFrame:
    """Change one input at a time. How does the best plan move, and what does a mistake cost?

    profit_lost is the cost of using the wrong input while the base case is true.
    """
    base, value = make_problem(home, model, settings)
    best = optimize_plan(base, settings.limits)
    changes: dict[str, Problem] = {
        "Base case": base,
        "Elasticity 20% weaker": replace(base, elasticity=base.elasticity * 0.8),
        "Elasticity 20% stronger": replace(base, elasticity=base.elasticity * 1.2),
        "Buyer demand 30% lower": replace(base, base_rate=base.base_rate * 0.7),
        "Buyer demand 30% higher": replace(base, base_rate=base.base_rate * 1.3),
        "Holding cost 50% lower": replace(base, holding_share=base.holding_share * 0.5),
        "Holding cost 50% higher": replace(base, holding_share=base.holding_share * 1.5),
        "Quality known exactly": replace(base, quality_sd=1e-6),
        "Quality twice as uncertain": replace(base, quality_sd=base.quality_sd * 2),
        "No charge for risk": replace(base, risk_aversion=0.0),
        "Charge for risk 5 times higher": replace(base, risk_aversion=base.risk_aversion * 5),
        "Liquidation discount 20%": replace(base, liquidation_discount=0.20),
    }
    purchase = settings.economics.purchase_price_share * home.predicted_value
    rows = []
    for name, problem in changes.items():
        plan = optimize_plan(problem, settings.limits)
        in_base = evaluate_plan(plan.log_prices, base)
        prices = value * np.exp(plan.log_prices)
        rows.append(
            {
                "case": name,
                "list_price": prices[0],
                "price_week_9": prices[8],
                "price_week_17": prices[16],
                "expected_weeks": plan.expected_weeks,
                "expected_profit": value * plan.expected_proceeds - purchase,
                "profit_risk": value * plan.risk,
                "profit_lost_if_wrong": value * (best.objective - in_base.objective),
            }
        )
    return pd.DataFrame(rows)


def example_plans(
    homes: dict[str, Home], model: DemandModel, settings: OptimizerSettings
) -> pd.DataFrame:
    """The recommended price in each week, as a share of the predicted value."""
    rows = []
    for name, home in homes.items():
        problem, value = make_problem(home, model, settings)
        plan = optimize_plan(problem, settings.limits)
        for week, log_price in enumerate(plan.log_prices, start=1):
            rows.append(
                {
                    "home": name,
                    "week": week,
                    "price": value * np.exp(log_price),
                    "price_to_predicted": value * np.exp(log_price) / home.predicted_value,
                    "still_unsold": 1.0 if week == 1 else 1 - plan.sold_by_week[week - 2],
                }
            )
    return pd.DataFrame(rows)
