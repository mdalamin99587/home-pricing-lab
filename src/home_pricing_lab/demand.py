"""Estimate how the list price changes demand.

The outcome is the number of offers: visitors who are willing to buy at the list price.
The question is by what percent offers fall when the list price rises by 1%.

Five answers, from naive to structural:

1. naive       Poisson regression of offers on the price. Ignores everything else.
2. controls    The same, plus the home features an analyst can see.
3. double_ml   Machine learning removes the effect of the visible features. It cannot
               remove hidden quality, because hidden quality is not in the data.
4. double_ml_iv  Double machine learning plus an instrument: the pricing style of the
               analyst, who was assigned at random.
5. structural  A demand model with hidden quality inside. It uses every week, not only
               the first one. In Stata: regress, predict residuals, then mepoisson.

ALL DATA USED HERE ARE SIMULATED.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.stats import f_oneway
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from home_pricing_lab.simulate import WEEKS_PER_YEAR, SimulatedMarket

logger = logging.getLogger(__name__)

VISIBLE_FEATURES = ["zone_code", "log_size", "age", "calendar_week", "log_predicted_value"]
TYPICAL_SQFT = 1800.0


@dataclass(frozen=True)
class Estimate:
    """An elasticity with its standard error."""

    method: str
    elasticity: float
    standard_error: float

    @property
    def low(self) -> float:
        return self.elasticity - 1.96 * self.standard_error

    @property
    def high(self) -> float:
        return self.elasticity + 1.96 * self.standard_error


# ---------------------------------------------------------------------------
# Data. Only columns that an analyst can see.
# ---------------------------------------------------------------------------


def demand_table(market: SimulatedMarket) -> pd.DataFrame:
    """One row per home per week, with offers, the relative price and the visible features."""
    features = market.listings[
        ["home_id", "zone", "sqft", "age", "analyst_id", "predicted_value", "first_list_price"]
    ]
    data = market.weekly.merge(features, on="home_id", validate="many_to_one")
    data["log_price"] = np.log(data["list_price"] / data["predicted_value"])
    data["log_first_price"] = np.log(data["first_list_price"] / data["predicted_value"])
    data["log_size"] = np.log(data["sqft"] / TYPICAL_SQFT)
    data["log_predicted_value"] = np.log(data["predicted_value"])
    data["zone_code"] = data["zone"].astype("category").cat.codes
    return data.sort_values(["home_id", "week_on_market"], ignore_index=True)


def season_columns(calendar_week: pd.Series | np.ndarray) -> np.ndarray:
    """A smooth yearly wave, written as a cosine and a sine."""
    angle = 2 * np.pi * np.asarray(calendar_week) / WEEKS_PER_YEAR
    return np.column_stack([np.cos(angle), np.sin(angle)])


# ---------------------------------------------------------------------------
# 1 and 2. Poisson regression.
# ---------------------------------------------------------------------------


def poisson_estimate(week1: pd.DataFrame, with_controls: bool) -> Estimate:
    """Stata: poisson offers log_price [i.zone log_size age season], vce(robust)"""
    columns: dict[str, pd.Series | np.ndarray] = {"log_price": week1["log_price"]}
    if with_controls:
        for zone in sorted(week1["zone"].unique())[1:]:
            columns[f"zone_{zone}"] = (week1["zone"] == zone).to_numpy(float)
        season = season_columns(week1["calendar_week"])
        columns |= {"log_size": week1["log_size"], "age": week1["age"]}
        columns |= {"cos": season[:, 0], "sin": season[:, 1]}
    design = sm.add_constant(pd.DataFrame(columns, index=week1.index))
    model = sm.GLM(week1["offers"], design, family=sm.families.Poisson())
    fit = model.fit(cov_type="HC1")
    name = "controls" if with_controls else "naive"
    return Estimate(name, float(fit.params["log_price"]), float(fit.bse["log_price"]))


# ---------------------------------------------------------------------------
# 3 and 4. Double machine learning, without and with an instrument.
# ---------------------------------------------------------------------------


def cross_fit_residuals(
    outcome: pd.Series, features: pd.DataFrame, n_folds: int, seed: int
) -> np.ndarray:
    """What is left of the outcome after machine learning predicts it from the features.

    Each home is predicted by a model that was trained on other homes.
    """
    left_over = np.empty(len(outcome))
    folds = KFold(n_folds, shuffle=True, random_state=seed)
    for train, held_out in folds.split(features):
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            early_stopping=False,
            random_state=seed,
        ).fit(features.iloc[train], outcome.iloc[train])
        left_over[held_out] = outcome.iloc[held_out] - model.predict(features.iloc[held_out])
    return left_over


def leave_one_out_style(price_residual: np.ndarray, analyst: np.ndarray) -> np.ndarray:
    """The average pricing style of the analyst, measured on all of the analyst's OTHER homes."""
    data = pd.DataFrame({"price": price_residual, "analyst": analyst})
    group = data.groupby("analyst")["price"]
    total, count = group.transform("sum"), group.transform("count")
    if (count < 2).any():
        raise ValueError("every analyst needs at least 2 homes")
    return ((total - data["price"]) / (count - 1)).to_numpy()


def joint_f_statistic(price_residual: np.ndarray, analyst: np.ndarray) -> float:
    """First stage F: do the analysts, taken together, move the price? Above 10 is the usual bar."""
    groups = [group.to_numpy() for _, group in pd.Series(price_residual).groupby(analyst)]
    return float(f_oneway(*groups).statistic)


def ratio_elasticity(
    method: str,
    outcome: np.ndarray,
    outcome_residual: np.ndarray,
    price_residual: np.ndarray,
    instrument: np.ndarray,
    cluster: np.ndarray | None,
) -> Estimate:
    """Slope of offers on price, divided by average offers, gives an elasticity.

    With instrument = price_residual this is ordinary double ML. With another instrument
    it is the IV version. Standard errors use the influence function of the ratio.
    """
    strength = np.mean(instrument * price_residual)
    slope = np.mean(instrument * outcome_residual) / strength
    average = outcome.mean()
    elasticity = slope / average
    influence = (
        instrument * (outcome_residual - slope * price_residual) / strength / average
        - elasticity * (outcome - average) / average
    )
    if cluster is not None:
        influence = pd.Series(influence).groupby(np.asarray(cluster)).sum().to_numpy()
        n_groups = len(influence)
        variance = np.sum(influence**2) / len(outcome) ** 2 * n_groups / (n_groups - 1)
    else:
        variance = np.mean(influence**2) / len(outcome)
    return Estimate(method, float(elasticity), float(np.sqrt(variance)))


@dataclass(frozen=True)
class DoubleMlResult:
    plain: Estimate
    with_instrument: Estimate
    first_stage_f: float


def double_ml(week1: pd.DataFrame, n_folds: int, seed: int) -> DoubleMlResult:
    """Stata has a similar tool: ivreg after residualizing, or ddml."""
    features = week1[VISIBLE_FEATURES]
    offers = week1["offers"].astype(float)
    offers_left = cross_fit_residuals(offers, features, n_folds, seed)
    price_left = cross_fit_residuals(week1["log_price"], features, n_folds, seed)
    analyst = week1["analyst_id"].to_numpy()
    style = leave_one_out_style(price_left, analyst)
    style = style - style.mean()
    y = offers.to_numpy()
    return DoubleMlResult(
        plain=ratio_elasticity("double_ml", y, offers_left, price_left, price_left, None),
        with_instrument=ratio_elasticity(
            "double_ml_iv", y, offers_left, price_left, style, cluster=analyst
        ),
        first_stage_f=joint_f_statistic(price_left, analyst),
    )


# ---------------------------------------------------------------------------
# 5. The structural demand model.
#
#   offers per week ~ Poisson(rate)
#   log(rate) = features + elasticity * [ log(price / predicted value) - hidden quality ]
#
# Hidden quality is split in two parts:
#   signal * v    what the first list price reveals. v is the part of the price that the
#                 features and the analyst's style do not explain.
#   the rest      random, with standard deviation quality_sd. We average over it.
# ---------------------------------------------------------------------------

DEMAND_FEATURES = ["log_size", "log_size_squared", "season_cos", "season_sin"]


@dataclass(frozen=True)
class DemandModel:
    """Everything needed to predict demand for a home at any price."""

    elasticity: float
    intercept: float
    zone_effects: dict[str, float]  # includes the base zone, with effect 0
    log_size: float
    log_size_squared: float
    season_cos: float
    season_sin: float
    quality_signal: float  # hidden quality predicted by one unit of v
    quality_sd: float  # hidden quality that stays unknown after seeing v
    price_intercept: float  # how analysts set the first price, needed to compute v
    price_zone_effects: dict[str, float]
    price_log_size: float
    price_log_size_squared: float
    analyst_styles: dict[int, float]  # averages to 0
    signal_sd: float  # standard deviation of v

    def to_dict(self) -> dict[str, Any]:
        """A plain dictionary that can be saved as JSON."""
        out = asdict(self)
        out["analyst_styles"] = {str(k): v for k, v in self.analyst_styles.items()}
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DemandModel:
        styles = {int(k): float(v) for k, v in raw["analyst_styles"].items()}
        return cls(**{**raw, "analyst_styles": styles})

    def base_rate(self, zone: str, sqft: float, calendar_weeks: np.ndarray) -> np.ndarray:
        """Offers per week for a home priced exactly at its true value."""
        if zone not in self.zone_effects:
            raise ValueError(f"unknown zone {zone!r}, expected one of {sorted(self.zone_effects)}")
        size = np.log(sqft / TYPICAL_SQFT)
        season = season_columns(calendar_weeks)
        return np.exp(
            self.intercept
            + self.zone_effects[zone]
            + self.log_size * size
            + self.log_size_squared * size**2
            + self.season_cos * season[:, 0]
            + self.season_sin * season[:, 1]
        )

    def price_surprise(
        self, zone: str, sqft: float, log_first_price: float, analyst_id: int | None
    ) -> float:
        """v: how far the analyst's price is from the usual price for such a home."""
        size = np.log(sqft / TYPICAL_SQFT)
        usual = (
            self.price_intercept
            + self.price_zone_effects[zone]
            + self.price_log_size * size
            + self.price_log_size_squared * size**2
        )
        style = 0.0 if analyst_id is None else self.analyst_styles[analyst_id]
        return float(log_first_price - usual - style)

    def beliefs_about_quality(
        self, price_surprise: float | np.ndarray | None, analyst_known: bool = True
    ) -> tuple[float | np.ndarray, float]:
        """Mean and standard deviation of hidden quality, given the analyst's price."""
        total = self.quality_signal**2 * self.signal_sd**2 + self.quality_sd**2
        if price_surprise is None:
            return 0.0, float(np.sqrt(total))
        if analyst_known:
            return self.quality_signal * price_surprise, self.quality_sd
        # Without the analyst's name, style and quality are mixed, so the price tells us less.
        style_variance = float(np.var(list(self.analyst_styles.values())))
        mixed = self.signal_sd**2 + style_variance
        signal = self.quality_signal * self.signal_sd**2 / mixed
        return signal * price_surprise, float(np.sqrt(total - signal**2 * mixed))


@dataclass(frozen=True)
class StructuralResult:
    estimate: Estimate
    model: DemandModel


def _first_stage(homes: pd.DataFrame, zones: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Design matrix and coefficients of: regress log_first_price i.zone size size^2 i.analyst"""
    columns = [(homes["zone"] == zone).to_numpy(float) for zone in zones[1:]]
    columns += [homes["log_size"].to_numpy(), homes["log_size"].to_numpy() ** 2]
    analysts = np.sort(homes["analyst_id"].unique())
    columns += [(homes["analyst_id"] == a).to_numpy(float) for a in analysts]
    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(design, homes["log_first_price"].to_numpy(), rcond=None)
    return design, coefficients


def _shrink_styles(
    log_price: np.ndarray, design: np.ndarray, gamma: np.ndarray, n_visible: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pull each analyst's estimated style toward the average style (empirical Bayes).

    A style is estimated from a few hundred homes, so it contains noise. If that noise is
    left in, it biases the elasticity toward the naive answer. Shrinking each style by its
    reliability removes the bias. Teacher value-added studies use the same idea.

    Returns a new design matrix D and the raw coefficients g, so that the shrunken
    prediction is D @ g. Writing it this way keeps the standard errors simple.
    """
    dummies = design[:, n_visible:]
    raw = gamma[n_visible:]
    noise = np.sum((log_price - design @ gamma) ** 2) / (len(log_price) - design.shape[1])
    error_variance = noise / dummies.sum(axis=0)
    true_variance = max(np.var(raw, ddof=1) - error_variance.mean(), 0.0)
    if true_variance == 0:
        raise ValueError("the analysts do not differ, so there is no instrument")
    reliability = true_variance / (true_variance + error_variance)
    shrunk = dummies * reliability + ((dummies @ (1 - reliability))[:, None] / len(raw))
    return np.column_stack([design[:, :n_visible], shrunk]), gamma


class _RandomQualityPoisson:
    """Log likelihood of a Poisson model with one normal random effect per home.

    The random effect is averaged out with Gauss-Hermite quadrature: a weighted sum over
    a few well chosen values of hidden quality.
    """

    def __init__(self, x: np.ndarray, offers: np.ndarray, home_start: np.ndarray, nodes: int):
        self.x, self.offers, self.start = x, offers.astype(float), home_start
        points, weights = hermegauss(nodes)
        self.points, self.log_weights = points, np.log(weights / weights.sum())
        self.home_offers = np.add.reduceat(self.offers, home_start)

    def per_home_scores(
        self, theta: np.ndarray, x: np.ndarray | None = None
    ) -> tuple[float, np.ndarray]:
        """Log likelihood (total) and its gradient for each home. theta = [b, log(sd)]."""
        x = self.x if x is None else x
        b, spread = theta[:-1], np.exp(theta[-1])
        index = x @ b
        rate = np.exp(index)
        home_rate = np.add.reduceat(rate, self.start)
        shift = spread * self.points
        log_terms = (
            self.log_weights
            + self.home_offers[:, None] * shift
            - home_rate[:, None] * np.exp(shift)
        )
        biggest = log_terms.max(axis=1, keepdims=True)
        terms = np.exp(log_terms - biggest)
        total = terms.sum(axis=1)
        weight = terms / total[:, None]
        value = np.sum(np.log(total) + biggest[:, 0]) + np.sum(self.offers * index)

        multiplier = weight @ np.exp(shift)
        rate_x = np.add.reduceat(rate[:, None] * x, self.start, axis=0)
        offers_x = np.add.reduceat(self.offers[:, None] * x, self.start, axis=0)
        slope = offers_x - multiplier[:, None] * rate_x
        inside = self.home_offers[:, None] - home_rate[:, None] * np.exp(shift)
        spread_slope = np.sum(weight * shift * inside, axis=1)
        return value, np.column_stack([slope, spread_slope])

    def hessian(self, theta: np.ndarray, step: float = 1e-5) -> np.ndarray:
        """Second derivatives of the total log likelihood, from differences of the gradient."""
        k = len(theta)
        out = np.empty((k, k))
        for j in range(k):
            move = np.zeros(k)
            move[j] = step
            up = self.per_home_scores(theta + move)[1].sum(axis=0)
            down = self.per_home_scores(theta - move)[1].sum(axis=0)
            out[j] = (up - down) / (2 * step)
        return (out + out.T) / 2

    def negative(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        value, scores = self.per_home_scores(theta)
        n = len(self.start)
        return -value / n, -scores.sum(axis=0) / n


def _maximize(likelihood: _RandomQualityPoisson) -> np.ndarray:
    """Start from an ordinary Poisson regression, search, then finish with Newton steps."""
    simple = sm.GLM(likelihood.offers, likelihood.x, family=sm.families.Poisson()).fit()
    start = np.append(np.asarray(simple.params), np.log(0.2))
    bounds = [(None, None)] * len(simple.params) + [(np.log(1e-3), np.log(2.0))]
    theta = minimize(likelihood.negative, start, jac=True, method="L-BFGS-B", bounds=bounds).x
    for _ in range(20):
        gradient = likelihood.negative(theta)[1]
        if np.abs(gradient).max() < 1e-9:
            return theta
        step = np.linalg.solve(-likelihood.hessian(theta) / len(likelihood.start), gradient)
        theta = theta - np.clip(step, -0.5, 0.5)
    if np.abs(likelihood.negative(theta)[1]).max() > 1e-6:
        raise RuntimeError("the structural model did not converge")
    return theta


def structural_model(data: pd.DataFrame, nodes: int = 12) -> StructuralResult:
    """Fit the structural demand model in two stages, with correct standard errors.

    Stata:
        regress log_first_price i.zone c.log_size##c.log_size i.analyst_id if week == 1
        predict v, residuals
        mepoisson offers log_price v i.zone c.log_size##c.log_size cos sin || home_id:
    We do two things that these Stata lines do not. Analyst styles are shrunk toward their
    average before v is computed, and the standard errors count that v is estimated.
    """
    home_start = np.flatnonzero(data["week_on_market"].to_numpy() == 1)
    homes = data.iloc[home_start]
    zones = sorted(data["zone"].unique())
    analysts = np.sort(homes["analyst_id"].unique())

    # Stage 1. The part of the first price that nothing visible explains.
    design, gamma = _first_stage(homes, zones)
    n_visible = design.shape[1] - len(analysts)
    design, gamma = _shrink_styles(homes["log_first_price"].to_numpy(), design, gamma, n_visible)
    v = homes["log_first_price"].to_numpy() - design @ gamma

    # Stage 2. Demand, with v and a random effect for the rest of hidden quality.
    home_of_row = np.cumsum(data["week_on_market"].to_numpy() == 1) - 1
    size = data["log_size"].to_numpy()
    x = np.column_stack(
        [
            data["log_price"],
            v[home_of_row],
            np.ones(len(data)),
            *[(data["zone"] == zone).to_numpy(float) for zone in zones[1:]],
            size,
            size**2,
            season_columns(data["calendar_week"]),
        ]
    )
    likelihood = _RandomQualityPoisson(x, data["offers"].to_numpy(), home_start, nodes)
    theta = _maximize(likelihood)

    standard_errors = _two_stage_errors(likelihood, theta, x, design, v, home_of_row)
    elasticity = float(theta[0])
    n_zone = len(zones) - 1
    size_at = 3 + n_zone
    # The shrunken style of each analyst, read off the first home of each one.
    first_home = [int(np.argmax(homes["analyst_id"].to_numpy() == a)) for a in analysts]
    styles = design[first_home, n_visible:] @ gamma[n_visible:]
    model = DemandModel(
        elasticity=elasticity,
        intercept=float(theta[2]),
        zone_effects=dict(zip(zones, [0.0, *map(float, theta[3:size_at])], strict=True)),
        log_size=float(theta[size_at]),
        log_size_squared=float(theta[size_at + 1]),
        season_cos=float(theta[size_at + 2]),
        season_sin=float(theta[size_at + 3]),
        quality_signal=float(-theta[1] / elasticity),
        quality_sd=float(np.exp(theta[-1]) / abs(elasticity)),
        price_intercept=float(styles.mean()),
        price_zone_effects=dict(zip(zones, [0.0, *map(float, gamma[:n_zone])], strict=True)),
        price_log_size=float(gamma[n_zone]),
        price_log_size_squared=float(gamma[n_zone + 1]),
        analyst_styles={
            int(a): float(s - styles.mean()) for a, s in zip(analysts, styles, strict=True)
        },
        signal_sd=float(v.std()),
    )
    logger.info("structural elasticity %.3f (se %.3f)", elasticity, standard_errors[0])
    return StructuralResult(Estimate("structural", elasticity, float(standard_errors[0])), model)


def _two_stage_errors(
    likelihood: _RandomQualityPoisson,
    theta: np.ndarray,
    x: np.ndarray,
    design: np.ndarray,
    v: np.ndarray,
    home_of_row: np.ndarray,
) -> np.ndarray:
    """Standard errors that also count the uncertainty of stage 1 (a stacked sandwich)."""
    step = 1e-5
    _, scores = likelihood.per_home_scores(theta)
    hessian = likelihood.hessian(theta)

    # How stage 2 scores move when v moves, and v moves when gamma moves.
    x_up, x_down = x.copy(), x.copy()
    x_up[:, 1] = (v + step)[home_of_row]
    x_down[:, 1] = (v - step)[home_of_row]
    score_by_v = (
        likelihood.per_home_scores(theta, x_up)[1] - likelihood.per_home_scores(theta, x_down)[1]
    ) / (2 * step)
    cross = -score_by_v.T @ design
    stage1_influence = np.linalg.lstsq(design.T @ design, (design * v[:, None]).T, rcond=None)[0]
    influence = np.linalg.solve(hessian, (scores + (cross @ stage1_influence).T).T)
    return np.sqrt(np.sum(influence**2, axis=1))


def simple_demand_model(data: pd.DataFrame) -> DemandModel:
    """The demand model of an analyst who uses controls but ignores hidden quality.

    Step 4 uses it to show what a biased elasticity costs.
    """
    week1 = data[data["week_on_market"] == 1]
    zones = sorted(data["zone"].unique())
    size = week1["log_size"].to_numpy()
    season = season_columns(week1["calendar_week"])
    dummies = [(week1["zone"] == zone).to_numpy(float) for zone in zones[1:]]
    x = np.column_stack([week1["log_price"], np.ones(len(week1)), *dummies, size, size**2, season])
    b = np.asarray(sm.GLM(week1["offers"], x, family=sm.families.Poisson()).fit().params)
    n_zone = len(zones) - 1
    return DemandModel(
        elasticity=float(b[0]),
        intercept=float(b[1]),
        zone_effects=dict(zip(zones, [0.0, *map(float, b[2 : 2 + n_zone])], strict=True)),
        log_size=float(b[2 + n_zone]),
        log_size_squared=float(b[3 + n_zone]),
        season_cos=float(b[4 + n_zone]),
        season_sin=float(b[5 + n_zone]),
        quality_signal=0.0,
        quality_sd=0.0,
        price_intercept=0.0,
        price_zone_effects=dict.fromkeys(zones, 0.0),
        price_log_size=0.0,
        price_log_size_squared=0.0,
        analyst_styles={int(a): 0.0 for a in sorted(week1["analyst_id"].unique())},
        signal_sd=1.0,
    )


def all_estimates(
    data: pd.DataFrame, n_folds: int, seed: int
) -> tuple[pd.DataFrame, DemandModel, float]:
    """Run the five methods. Returns a table, the structural model and the first stage F."""
    week1 = data[data["week_on_market"] == 1]
    ml = double_ml(week1, n_folds, seed)
    structural = structural_model(data)
    estimates = [
        poisson_estimate(week1, with_controls=False),
        poisson_estimate(week1, with_controls=True),
        ml.plain,
        ml.with_instrument,
        structural.estimate,
    ]
    table = pd.DataFrame(
        [
            {
                "method": e.method,
                "elasticity": e.elasticity,
                "standard_error": e.standard_error,
                "low": e.low,
                "high": e.high,
            }
            for e in estimates
        ]
    )
    return table, structural.model, ml.first_stage_f
