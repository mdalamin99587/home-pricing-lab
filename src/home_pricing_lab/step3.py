"""Run Step 3: estimate the elasticity, then repeat on many simulated markets."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from home_pricing_lab.config import SimulationConfig
from home_pricing_lab.demand import DemandModel, all_estimates, demand_table
from home_pricing_lab.simulate import simulate_market

logger = logging.getLogger(__name__)


def _one_market(task: tuple[SimulationConfig, int]) -> pd.DataFrame:
    config, n_folds = task
    data = demand_table(simulate_market(config))
    with threadpool_limits(1):  # one thread per worker, so that workers do not compete
        table, _, _ = all_estimates(data, n_folds, config.seed)
    return table.assign(seed=config.seed)


def repeat_on_new_markets(
    config: SimulationConfig, seeds: Sequence[int], n_folds: int, workers: int
) -> pd.DataFrame:
    """Simulate one market per seed and run all five methods on each."""
    tasks = [(replace(config, seed=seed), n_folds) for seed in seeds]
    if workers <= 1:
        tables = [_one_market(task) for task in tasks]
    else:
        with ProcessPoolExecutor(workers) as pool:
            tables = list(pool.map(_one_market, tasks))
    return pd.concat(tables, ignore_index=True)


def summarize_repeats(repeats: pd.DataFrame, truth: float) -> pd.DataFrame:
    """Bias, spread, and how often the 95% interval contains the true elasticity."""
    rows = []
    for method, group in repeats.groupby("method", sort=False):
        estimates = group["elasticity"]
        rows.append(
            {
                "method": method,
                "markets": len(group),
                "average_estimate": estimates.mean(),
                "bias": estimates.mean() - truth,
                "bias_standard_error": estimates.std() / np.sqrt(len(group)),
                "spread": estimates.std(),
                "average_reported_se": group["standard_error"].mean(),
                "coverage_95": ((group["low"] <= truth) & (truth <= group["high"])).mean(),
            }
        )
    return pd.DataFrame(rows)


def true_demand_model(config: SimulationConfig, analyst_styles: np.ndarray) -> DemandModel:
    """The answer key, written in the same form as the estimated model. For checking only."""
    b, lp = config.buyers, config.list_price
    zones = sorted(config.zones)
    base = config.zones[zones[0]]
    peak = 2 * np.pi * b.season_peak_week / 52
    quality_variance = config.home_value.hidden_quality_sd**2
    signal_variance = lp.quality_passthrough**2 * quality_variance + lp.noise_sd**2
    signal = lp.quality_passthrough * quality_variance / signal_variance
    return DemandModel(
        elasticity=config.demand.price_elasticity,
        intercept=float(
            np.log(b.arrivals_per_week * config.demand.buy_probability_at_value) + base.buyers
        ),
        zone_effects={z: config.zones[z].buyers - base.buyers for z in zones},
        log_size=0.0,
        log_size_squared=b.unusual_size_effect,
        season_cos=float(b.season_strength * np.cos(peak)),
        season_sin=float(b.season_strength * np.sin(peak)),
        quality_signal=signal,
        quality_sd=float(np.sqrt(quality_variance - signal**2 * signal_variance)),
        price_intercept=float(lp.base_premium + base.premium + np.mean(analyst_styles)),
        price_zone_effects={z: config.zones[z].premium - base.premium for z in zones},
        price_log_size=0.0,
        price_log_size_squared=lp.unusual_size_premium,
        analyst_styles={
            a: float(style - np.mean(analyst_styles)) for a, style in enumerate(analyst_styles)
        },
        signal_sd=float(np.sqrt(signal_variance)),
    )


def average_sale_probability(
    model: DemandModel, homes: pd.DataFrame, log_prices: np.ndarray, weeks: int
) -> np.ndarray:
    """Share of homes sold within some weeks if ALL homes were listed at the same relative price.

    This is the causal demand curve: we set the price, so price and quality are unrelated.
    """
    calendar = (homes["list_week"].to_numpy()[:, None] + np.arange(weeks)) % 52
    exposure = np.array(
        [
            model.base_rate(zone, sqft, row).sum()
            for zone, sqft, row in zip(homes["zone"], homes["sqft"], calendar, strict=True)
        ]
    )
    total_sd = np.sqrt(model.quality_signal**2 * model.signal_sd**2 + model.quality_sd**2)
    points, weights = np.polynomial.hermite_e.hermegauss(15)
    weights = weights / weights.sum()
    curve = []
    for log_price in log_prices:
        rate = np.exp(model.elasticity * (log_price - total_sd * points))
        curve.append(np.mean(1 - np.exp(-exposure[:, None] * rate) @ weights))
    return np.array(curve)
