"""Choose the list price and the weekly price cuts.

The goal is expected profit, minus holding cost, minus a charge for risk.

We never know the hidden quality of a home for certain. Each week without a sale is a
sign that the quality is lower than we thought. That is why the best plan cuts the price
over time, even though demand itself does not change.

Money is measured as a share of our best guess of the home's value. That makes the problem
the same for a $200,000 home and an $800,000 home, except for the fixed weekly cost.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.polynomial.hermite_e import hermegauss
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

from home_pricing_lab.config import HoldingCost
from home_pricing_lab.demand import TYPICAL_SQFT, DemandModel
from home_pricing_lab.simulate import WEEKS_PER_YEAR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Economics:
    purchase_price_share: float
    selling_cost_share: float
    liquidation_discount: float
    holding: HoldingCost

    def __post_init__(self) -> None:
        for name in ("selling_cost_share", "liquidation_discount"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1")

    def weekly_holding_cost(self, value: float | np.ndarray) -> float | np.ndarray:
        rate = self.holding.annual_financing_rate + self.holding.annual_tax_insurance_rate
        return value * rate / WEEKS_PER_YEAR + self.holding.fixed_weekly_cost


@dataclass(frozen=True)
class Limits:
    max_weeks: int
    lowest_list_price: float
    highest_list_price: float
    max_weekly_cut: float

    def __post_init__(self) -> None:
        if self.max_weeks < 1:
            raise ValueError("max_weeks must be at least 1")
        if not self.lowest_list_price < self.highest_list_price:
            raise ValueError("lowest_list_price must be below highest_list_price")
        if not 0 <= self.max_weekly_cut < 1:
            raise ValueError("max_weekly_cut must be between 0 and 1")


@dataclass(frozen=True)
class OptimizerSettings:
    economics: Economics
    limits: Limits
    risk_aversion: float

    def __post_init__(self) -> None:
        if self.risk_aversion < 0:
            raise ValueError("risk_aversion cannot be negative")


def load_optimizer_settings(path: str | Path, holding: HoldingCost) -> OptimizerSettings:
    """Read config/optimizer.yaml. Holding costs come from the simulation settings."""
    with open(path, encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    return OptimizerSettings(
        economics=Economics(**raw["economics"], holding=holding),
        limits=Limits(**raw["limits"]),
        risk_aversion=float(raw["risk"]["risk_aversion"]),
    )


@dataclass(frozen=True)
class Problem:
    """One home, in units of our best guess of its value."""

    base_rate: np.ndarray  # offers per week if priced at true value, one entry per week
    elasticity: float
    quality_sd: float  # what we do not know about quality
    holding_share: float  # weekly holding cost
    selling_cost_share: float
    liquidation_discount: float
    risk_aversion: float


@dataclass(frozen=True)
class PlanResult:
    """What a price plan is expected to do. Shares of the best guess of value."""

    log_prices: np.ndarray
    expected_proceeds: float  # sale price minus selling and holding cost
    risk: float  # standard deviation of the proceeds
    objective: float
    expected_weeks: float
    sold_by_week: np.ndarray  # probability of a sale by the end of each week


def _evaluate(
    log_prices: np.ndarray, problem: Problem, nodes: int = 15
) -> tuple[PlanResult, np.ndarray]:
    """Exact expected result of a plan, and the gradient of the objective in each price."""
    weeks = len(log_prices)
    points, weights = hermegauss(nodes)
    weights = weights / weights.sum()
    quality = problem.quality_sd * points
    week_number = np.arange(1, weeks + 1)

    # Chance that the home is still unsold after each week, for each level of quality.
    offers = problem.base_rate * np.exp(problem.elasticity * log_prices)
    pull = np.exp(-problem.elasticity * quality)  # better homes get more offers
    unsold = np.exp(-np.cumsum(offers)[:, None] * pull)
    before = np.vstack([np.ones(nodes), unsold[:-1]])
    sale = before - unsold

    keep = 1 - problem.selling_cost_share
    if_sold = np.exp(log_prices) * keep - problem.holding_share * week_number
    if_not = (
        np.exp(quality) * (1 - problem.liquidation_discount) * keep - problem.holding_share * weeks
    )

    sale_chance = sale @ weights
    mean = sale_chance @ if_sold + (unsold[-1] * if_not) @ weights
    square = sale_chance @ if_sold**2 + (unsold[-1] * if_not**2) @ weights
    risk = np.sqrt(max(square - mean**2, 1e-12))
    objective = mean - problem.risk_aversion * risk

    def slope(value_sold: np.ndarray, value_unsold: np.ndarray, own: np.ndarray) -> np.ndarray:
        # How the average changes when one price moves: directly, and through sale timing.
        gain = np.empty((weeks, nodes))
        gain[:-1] = (value_sold[1:] - value_sold[:-1])[:, None]
        gain[-1] = value_unsold - value_sold[-1]
        by_exposure = -(gain * unsold * pull) @ weights
        later = np.cumsum(by_exposure[::-1])[::-1]
        return sale_chance * own + later * problem.elasticity * offers

    own_slope = np.exp(log_prices) * keep
    mean_slope = slope(if_sold, if_not, own_slope)
    square_slope = slope(if_sold**2, if_not**2, 2 * if_sold * own_slope)
    risk_slope = (square_slope - 2 * mean * mean_slope) / (2 * risk)
    gradient = mean_slope - problem.risk_aversion * risk_slope

    survival = unsold @ weights
    result = PlanResult(
        log_prices=log_prices,
        expected_proceeds=float(mean),
        risk=float(risk),
        objective=float(objective),
        expected_weeks=float(1 + survival[:-1].sum()),
        sold_by_week=1 - survival,
    )
    return result, gradient


def evaluate_plan(log_prices: np.ndarray, problem: Problem) -> PlanResult:
    """Expected proceeds, risk and time on market of any price plan."""
    log_prices = np.asarray(log_prices, dtype=float)
    if log_prices.shape != problem.base_rate.shape:
        raise ValueError("the plan and the base rate need the same number of weeks")
    return _evaluate(log_prices, problem)[0]


def optimize_plan(
    problem: Problem,
    limits: Limits,
    allow_cuts: bool = True,
    warm_start: np.ndarray | None = None,
) -> PlanResult:
    """Find the best first price and the best weekly cuts.

    The search starts from three different plans and keeps the best result. A warm_start
    (the plan of a very similar home) replaces the three starts and saves time.
    """
    weeks = len(problem.base_rate)
    # The choices are the first price and one cut (0 or more) for each later week.
    to_prices = np.hstack([np.ones((weeks, 1)), -np.tri(weeks, weeks - 1, -1)])
    cut = -np.log1p(-limits.max_weekly_cut) if allow_cuts else 0.0
    bounds = [(limits.lowest_list_price, limits.highest_list_price)] + [(0, cut)] * (weeks - 1)

    def negative(choice: np.ndarray) -> tuple[float, np.ndarray]:
        result, gradient = _evaluate(to_prices @ choice, problem)
        return -result.objective, -(to_prices.T @ gradient)

    if warm_start is not None:
        starts = [np.r_[warm_start[0], -np.diff(warm_start)]]
    else:
        starts = [
            np.r_[first, np.full(weeks - 1, step)]
            for first, step in [(0.05, 0.005), (0.0, 0.0), (0.15, 0.01)]
        ]
    best = None
    for start in starts:
        start = np.clip(start, [b[0] for b in bounds], [b[1] for b in bounds])
        fit = minimize(
            negative,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
        )
        if best is None or fit.fun < best.fun:
            best = fit
    assert best is not None
    return evaluate_plan(to_prices @ best.x, problem)


# ---------------------------------------------------------------------------
# From a real home to the problem above, and back to dollars.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Home:
    predicted_value: float
    zone: str
    sqft: float
    list_week: int  # calendar week, 0 to 51
    analyst_price: float | None = None  # what an analyst proposes, if we have it
    analyst_id: int | None = None

    def __post_init__(self) -> None:
        if self.predicted_value <= 0 or self.sqft <= 0:
            raise ValueError("predicted_value and sqft must be positive")
        if not 0 <= self.list_week < WEEKS_PER_YEAR:
            raise ValueError("list_week must be between 0 and 51")
        if self.analyst_price is not None and self.analyst_price <= 0:
            raise ValueError("analyst_price must be positive")


@dataclass(frozen=True)
class Recommendation:
    """A price plan in dollars."""

    best_guess_of_value: float
    list_prices: np.ndarray  # one price per week, used while the home is unsold
    expected_profit: float
    profit_risk: float
    expected_weeks: float
    sold_within_4_weeks: float
    sold_within_max_weeks: float


def best_guess(home: Home, model: DemandModel) -> tuple[float, float]:
    """Predicted value, corrected for what the analyst's price reveals about hidden quality."""
    surprise = None
    if home.analyst_price is not None:
        log_price = float(np.log(home.analyst_price / home.predicted_value))
        known = home.analyst_id if home.analyst_id in model.analyst_styles else None
        surprise = model.price_surprise(home.zone, home.sqft, log_price, known)
        mean, sd = model.beliefs_about_quality(surprise, analyst_known=known is not None)
    else:
        mean, sd = model.beliefs_about_quality(None)
    return home.predicted_value * float(np.exp(mean)), sd


def make_problem(
    home: Home, model: DemandModel, settings: OptimizerSettings
) -> tuple[Problem, float]:
    economics, limits = settings.economics, settings.limits
    value, quality_sd = best_guess(home, model)
    calendar = (home.list_week + np.arange(limits.max_weeks)) % WEEKS_PER_YEAR
    problem = Problem(
        base_rate=model.base_rate(home.zone, home.sqft, calendar),
        elasticity=model.elasticity,
        quality_sd=quality_sd,
        holding_share=float(economics.weekly_holding_cost(home.predicted_value)) / value,
        selling_cost_share=economics.selling_cost_share,
        liquidation_discount=economics.liquidation_discount,
        risk_aversion=settings.risk_aversion,
    )
    return problem, value


def in_dollars(plan: PlanResult, home: Home, value: float, economics: Economics) -> Recommendation:
    purchase = economics.purchase_price_share * home.predicted_value
    return Recommendation(
        best_guess_of_value=value,
        list_prices=value * np.exp(plan.log_prices),
        expected_profit=value * plan.expected_proceeds - purchase,
        profit_risk=value * plan.risk,
        expected_weeks=plan.expected_weeks,
        sold_within_4_weeks=float(plan.sold_by_week[min(3, len(plan.sold_by_week) - 1)]),
        sold_within_max_weeks=float(plan.sold_by_week[-1]),
    )


def recommend(home: Home, model: DemandModel, settings: OptimizerSettings) -> Recommendation:
    """The full answer for one home. This is what the API returns."""
    problem, value = make_problem(home, model, settings)
    plan = optimize_plan(problem, settings.limits)
    logger.debug("first price for %s: %.0f", home, value * np.exp(plan.log_prices[0]))
    return in_dollars(plan, home, value, settings.economics)


# ---------------------------------------------------------------------------
# Many homes at once. Solving 20,000 problems one by one is slow, so we solve a grid
# of typical problems and interpolate between them.
# ---------------------------------------------------------------------------


class PricePolicy:
    """Price plans for a whole table of listings."""

    def __init__(
        self,
        model: DemandModel,
        settings: OptimizerSettings,
        use_analyst_price: bool = True,
        allow_cuts: bool = True,
        grid_size: tuple[int, int, int] = (9, 13, 4),
    ) -> None:
        self.model = model
        self.economics, self.limits = settings.economics, settings.limits
        self.risk_aversion = settings.risk_aversion
        self.use_analyst_price, self.allow_cuts = use_analyst_price, allow_cuts
        self.grid_size = grid_size

    def _home_columns(self, listings: pd.DataFrame) -> tuple[np.ndarray, ...]:
        m = self.model
        size = np.log(listings["sqft"].to_numpy() / TYPICAL_SQFT)
        level = (
            m.intercept
            + listings["zone"].map(m.zone_effects).to_numpy(float)
            + m.log_size * size
            + m.log_size_squared * size**2
        )
        predicted = listings["predicted_value"].to_numpy()
        if self.use_analyst_price:
            log_price = np.log(listings["first_list_price"].to_numpy() / predicted)
            usual = (
                m.price_intercept
                + listings["zone"].map(m.price_zone_effects).to_numpy(float)
                + m.price_log_size * size
                + m.price_log_size_squared * size**2
                + listings["analyst_id"].map(m.analyst_styles).to_numpy(float)
            )
            mean, sd = m.beliefs_about_quality(log_price - usual)
        else:
            mean, sd = m.beliefs_about_quality(None)
        value = predicted * np.exp(mean)
        holding = np.asarray(self.economics.weekly_holding_cost(predicted)) / value
        return level, holding, value, np.full(len(listings), sd)

    def plan(self, listings: pd.DataFrame) -> np.ndarray:
        """A table of dollar prices: one row per home, one column per week."""
        level, holding, value, sd = self._home_columns(listings)
        n_level, n_week, n_hold = self.grid_size
        level_axis = np.linspace(level.min() - 1e-6, level.max() + 1e-6, n_level)
        hold_axis = np.linspace(holding.min() - 1e-9, holding.max() + 1e-9, n_hold)
        week_axis = np.linspace(0, WEEKS_PER_YEAR, n_week)
        m, weeks = self.model, self.limits.max_weeks
        plans = np.empty((n_level, n_week, n_hold, weeks))
        previous: np.ndarray | None = None
        for j, list_week in enumerate(week_axis):
            angle = 2 * np.pi * (list_week + np.arange(weeks)) / WEEKS_PER_YEAR
            season = m.season_cos * np.cos(angle) + m.season_sin * np.sin(angle)
            for i, one_level in enumerate(level_axis):
                base = Problem(
                    base_rate=np.exp(one_level + season),
                    elasticity=m.elasticity,
                    quality_sd=float(sd[0]),
                    holding_share=0.0,
                    selling_cost_share=self.economics.selling_cost_share,
                    liquidation_discount=self.economics.liquidation_discount,
                    risk_aversion=self.risk_aversion,
                )
                for k, share in enumerate(hold_axis):
                    problem = replace(base, holding_share=float(share))
                    near = plans[i - 1, j, k] if i > 0 else previous
                    plan = optimize_plan(problem, self.limits, self.allow_cuts, near)
                    plans[i, j, k] = plan.log_prices
                    if i == 0:
                        previous = plan.log_prices
        interpolate = RegularGridInterpolator((level_axis, week_axis, hold_axis), plans)
        where = np.column_stack([level, listings["list_week"].to_numpy(float), holding])
        return value[:, None] * np.exp(interpolate(where))


def realized_profit(
    listings: pd.DataFrame, true_value: np.ndarray, economics: Economics
) -> np.ndarray:
    """Dollar profit of each simulated listing after it sold or was liquidated."""
    predicted = listings["predicted_value"].to_numpy()
    sold = listings["sold"].to_numpy() == 1
    liquidation = true_value * (1 - economics.liquidation_discount)
    price = np.where(sold, listings["sale_price"].fillna(0).to_numpy(), liquidation)
    holding = np.asarray(economics.weekly_holding_cost(predicted)) * listings["weeks_on_market"]
    return np.asarray(
        price * (1 - economics.selling_cost_share)
        - holding
        - economics.purchase_price_share * predicted
    )
