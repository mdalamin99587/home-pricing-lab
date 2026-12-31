"""Simulate a housing marketplace whose true parameters we know.

The story, in order:

1. Each home has a true value. Part of it comes from things in the data
   (size, age, zone). Part of it is hidden quality that people can see
   but the data does not show.
2. A pricing analyst, assigned at random, sets the list price. Better hidden
   quality leads to a higher list price. This creates the endogeneity problem.
3. Every week some buyers visit. Each one buys with a probability that falls
   when the price is high relative to the TRUE value.
4. If nobody buys, the home stays listed, costs money, and may get a price cut.

ALL DATA MADE BY THIS FILE IS SIMULATED.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from home_pricing_lab.config import SimulationConfig

WEEKS_PER_YEAR = 52


@dataclass(frozen=True)
class SimulatedMarket:
    """The four tables the simulation makes."""

    listings: pd.DataFrame  # one row per home, what an analyst can see
    weekly: pd.DataFrame  # one row per home per week on the market
    truth_homes: pd.DataFrame  # hidden quality and true value (answer key)
    truth_analysts: pd.DataFrame  # each analyst's true pricing style (answer key)


# ---------------------------------------------------------------------------
# Formulas. Small functions, so each one can be tested alone.
# ---------------------------------------------------------------------------


def unusual_size(sqft: np.ndarray, config: SimulationConfig) -> np.ndarray:
    """0 for a typical home, larger for very small or very large homes."""
    return np.log(sqft / config.home_value.sqft_median) ** 2


def expected_arrivals(
    zone_buyers: np.ndarray,
    unusual: np.ndarray,
    calendar_week: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Average number of buyers who visit a home in one week."""
    b = config.buyers
    angle = 2 * np.pi * (calendar_week - b.season_peak_week) / WEEKS_PER_YEAR
    season = b.season_strength * np.cos(angle)
    return b.arrivals_per_week * np.exp(zone_buyers + season + b.unusual_size_effect * unusual)


def buy_probability(
    price: np.ndarray, true_value: np.ndarray, config: SimulationConfig
) -> np.ndarray:
    """Chance that one visiting buyer is willing to pay the list price.

    Constant elasticity demand: p = p0 * (price / true value) ** elasticity
    """
    d = config.demand
    probability = d.buy_probability_at_value * (price / true_value) ** d.price_elasticity
    return np.minimum(probability, 1.0)


def weekly_sale_probability(arrivals: np.ndarray, buy_prob: np.ndarray) -> np.ndarray:
    """Chance that at least one buyer says yes in a week.

    If visits are Poisson(arrivals), then willing buyers are Poisson(arrivals * buy_prob),
    so P(no willing buyer) = exp(-arrivals * buy_prob).
    """
    return 1 - np.exp(-arrivals * buy_prob)


def weekly_holding_cost(home_value: np.ndarray, config: SimulationConfig) -> np.ndarray:
    """Dollars it costs to own an unsold home for one week."""
    h = config.holding_cost
    yearly_rate = h.annual_financing_rate + h.annual_tax_insurance_rate
    return home_value * yearly_rate / WEEKS_PER_YEAR + h.fixed_weekly_cost


# ---------------------------------------------------------------------------
# The simulation itself.
# ---------------------------------------------------------------------------


def simulate_homes(
    config: SimulationConfig,
    rng: np.random.Generator,
    analyst_styles: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Make the homes, their true values, and their first list prices.

    Pass analyst_styles to get new homes that are priced by the same analysts as before.
    """
    n = config.n_homes
    hv = config.home_value
    lp = config.list_price

    # What the data shows about each home.
    zone_names = np.array(list(config.zones))
    zone_shares = np.array([zone.share for zone in config.zones.values()])
    zone = rng.choice(zone_names, size=n, p=zone_shares)
    sqft = np.round(hv.sqft_median * np.exp(rng.normal(0, hv.sqft_log_sd, n)))
    age = rng.integers(0, hv.age_max + 1, n)
    list_week = rng.integers(0, WEEKS_PER_YEAR, n)

    # True value = visible part * hidden part.
    zone_value = np.array([config.zones[z].value for z in zone])
    log_visible_value = (
        np.log(hv.base_value)
        + hv.size_elasticity * np.log(sqft / hv.sqft_median)
        + hv.age_effect * (age - hv.age_max / 2)
        + zone_value
    )
    hidden_quality = rng.normal(0, hv.hidden_quality_sd, n)
    predicted_value = np.exp(log_visible_value)
    true_value = np.exp(log_visible_value + hidden_quality)

    # Analysts are assigned at random. Their style moves the price but has nothing to do
    # with the home. That is why analyst_id can be an instrument in Step 3.
    analyst_style = (
        rng.normal(0, lp.analyst_style_sd, lp.n_analysts)
        if analyst_styles is None
        else np.asarray(analyst_styles, dtype=float)
    )
    if len(analyst_style) != lp.n_analysts:
        raise ValueError("analyst_styles needs one style per analyst")
    analyst_id = rng.integers(0, lp.n_analysts, n)
    if lp.sorting_on_quality > 0:
        # Stress test: some of the best homes go to the analysts who price the highest.
        # This breaks the random assignment, so the instrument is no longer valid.
        sorted_homes = rng.random(n) < lp.sorting_on_quality
        quality_rank = np.argsort(np.argsort(hidden_quality)) / n
        matched = np.argsort(analyst_style)[(quality_rank * lp.n_analysts).astype(int)]
        analyst_id = np.where(sorted_homes, matched, analyst_id)

    zone_premium = np.array([config.zones[z].premium for z in zone])
    log_premium = (
        lp.base_premium
        + lp.quality_passthrough * hidden_quality  # <- the endogeneity problem
        + zone_premium
        + lp.unusual_size_premium * unusual_size(sqft, config)
        + analyst_style[analyst_id]
        + rng.normal(0, lp.noise_sd, n)
    )
    first_list_price = predicted_value * np.exp(log_premium)

    home_id = np.arange(n)
    listings = pd.DataFrame(
        {
            "home_id": home_id,
            "zone": zone,
            "sqft": sqft,
            "age": age,
            "list_week": list_week,
            "analyst_id": analyst_id,
            "predicted_value": predicted_value,
            "first_list_price": first_list_price,
        }
    )
    truth_homes = pd.DataFrame(
        {"home_id": home_id, "hidden_quality": hidden_quality, "true_value": true_value}
    )
    truth_analysts = pd.DataFrame(
        {"analyst_id": np.arange(lp.n_analysts), "analyst_style": analyst_style}
    )
    return listings, truth_homes, truth_analysts


def simulate_weeks(
    listings: pd.DataFrame,
    true_value: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
    price_plan: np.ndarray | None = None,
) -> pd.DataFrame:
    """Follow every home week by week until it sells or max_weeks is reached.

    Without a price_plan, homes start at first_list_price and get random price cuts.
    With one (a table of homes by weeks), each home follows its own planned prices.
    """
    cuts = config.price_cuts
    zone_buyers = np.array([config.zones[z].buyers for z in listings["zone"]])
    unusual = unusual_size(listings["sqft"].to_numpy(), config)
    list_week = listings["list_week"].to_numpy()

    if price_plan is not None and price_plan.shape != (len(listings), config.max_weeks):
        raise ValueError("price_plan needs one row per home and one column per week")
    price = listings["first_list_price"].to_numpy().copy()
    still_listed: np.ndarray = np.arange(len(listings))  # row numbers of unsold homes
    weeks = []

    for week in range(1, config.max_weeks + 1):
        if len(still_listed) == 0:
            break
        i = still_listed

        # 1. Set the price at the start of the week.
        if price_plan is not None:
            planned = price_plan[i, week - 1]
            price_cut = (planned < price[i]) if week > 1 else np.zeros(len(i), dtype=bool)
            price[i] = planned
        else:
            if week >= cuts.first_cut_week:
                price_cut = rng.random(len(i)) < cuts.weekly_chance
            else:
                price_cut = np.zeros(len(i), dtype=bool)
            price[i] = np.where(price_cut, price[i] * (1 - cuts.cut_size), price[i])

        # 2. Buyers visit, and some of them are willing to buy.
        calendar_week = (list_week[i] + week - 1) % WEEKS_PER_YEAR
        arrivals = expected_arrivals(zone_buyers[i], unusual[i], calendar_week, config)
        visits = rng.poisson(arrivals)
        offers = rng.binomial(visits, buy_probability(price[i], true_value[i], config))

        # 3. One offer is enough to sell, at the current list price.
        sold = offers >= 1
        weeks.append(
            pd.DataFrame(
                {
                    "home_id": listings["home_id"].to_numpy()[i],
                    "week_on_market": week,
                    "calendar_week": calendar_week,
                    "list_price": price[i],
                    "price_cut": price_cut.astype(int),
                    "visits": visits,
                    "offers": offers,
                    "sold": sold.astype(int),
                }
            )
        )
        still_listed = i[~sold]

    weekly = pd.concat(weeks, ignore_index=True)
    return weekly.sort_values(["home_id", "week_on_market"], ignore_index=True)


def add_outcomes(
    listings: pd.DataFrame, weekly: pd.DataFrame, config: SimulationConfig
) -> pd.DataFrame:
    """Add the final result of each listing: sold or not, weeks, price, holding cost."""
    result = weekly.groupby("home_id").agg(
        sold=("sold", "max"),
        weeks_on_market=("week_on_market", "max"),
        n_price_cuts=("price_cut", "sum"),
        last_list_price=("list_price", "last"),
    )
    listings = listings.merge(result, on="home_id", validate="one_to_one")
    listings["sale_price"] = listings["last_list_price"].where(listings["sold"] == 1)
    weekly_cost = weekly_holding_cost(listings["predicted_value"].to_numpy(), config)
    listings["total_holding_cost"] = weekly_cost * listings["weeks_on_market"]
    return listings


def simulate_market(config: SimulationConfig) -> SimulatedMarket:
    """Run the whole simulation. The same config always gives the same data."""
    rng = np.random.default_rng(config.seed)
    listings, truth_homes, truth_analysts = simulate_homes(config, rng)
    weekly = simulate_weeks(listings, truth_homes["true_value"].to_numpy(), config, rng)
    listings = add_outcomes(listings, weekly, config)
    return SimulatedMarket(listings, weekly, truth_homes, truth_analysts)


def save_market(market: SimulatedMarket, config: SimulationConfig, folder: str | Path) -> None:
    """Save the data. The answer key goes in its own folder, so we cannot use it by mistake."""
    folder = Path(folder)
    truth_folder = folder / "truth"
    truth_folder.mkdir(parents=True, exist_ok=True)

    market.listings.to_csv(folder / "listings.csv", index=False)
    market.weekly.to_csv(folder / "weekly.csv", index=False)
    market.truth_homes.to_csv(truth_folder / "homes.csv", index=False)
    market.truth_analysts.to_csv(truth_folder / "analysts.csv", index=False)

    record = {
        "label": "SIMULATED DATA. Parameters are assumptions, not estimates.",
        "parameters": config.to_dict(),
    }
    text = json.dumps(record, indent=2)
    (truth_folder / "true_parameters.json").write_text(text, encoding="utf-8")
