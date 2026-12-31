"""Shared test data. A smaller market, so the tests run fast."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from home_pricing_lab.config import SimulationConfig, load_config
from home_pricing_lab.simulate import SimulatedMarket, simulate_market

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config() -> SimulationConfig:
    return replace(load_config(PROJECT / "config" / "simulation.yaml"), n_homes=5000)


@pytest.fixture(scope="session")
def market(config: SimulationConfig) -> SimulatedMarket:
    return simulate_market(config)


@pytest.fixture(scope="session")
def fake_raw_sales() -> pd.DataFrame:
    """MADE-UP sales with the same columns as the King County file. Only for tests."""
    rng = np.random.default_rng(1)
    n = 4000
    day = rng.integers(0, 390, n)
    date = pd.Timestamp("2014-05-02") + pd.to_timedelta(day, unit="D")
    sqft = np.round(np.exp(rng.normal(7.5, 0.4, n)))
    zipcode = rng.choice([98001, 98002, 98003, 98004], n)
    year = rng.integers(1900, 2015, n)
    log_price = (
        12.9
        + 0.8 * np.log(sqft / 1800)
        + 0.2 * (zipcode - 98001)
        - 0.002 * (2014 - year)
        + rng.normal(0, 0.10, n)
    )
    return pd.DataFrame(
        {
            "id": [f"{i:05d}" for i in range(n)],
            "date": date,
            "price": np.round(np.exp(log_price)),
            "bedrooms": rng.integers(2, 5, n),
            "bathrooms": rng.integers(1, 4, n),
            "sqft_living": sqft,
            "sqft_lot": np.round(np.exp(rng.normal(9, 0.5, n))),
            "floors": rng.integers(1, 3, n),
            "waterfront": rng.integers(0, 2, n),
            "view": rng.integers(0, 5, n),
            "condition": rng.integers(1, 6, n),
            "grade": rng.integers(5, 10, n),
            "sqft_basement": rng.choice([0, 500], n),
            "yr_built": year,
            "yr_renovated": np.zeros(n, dtype=int),
            "zipcode": zipcode,
            "lat": rng.uniform(47.2, 47.8, n),
            "long": rng.uniform(-122.5, -121.5, n),
            "sqft_living15": sqft,
            "sqft_lot15": np.round(np.exp(rng.normal(9, 0.5, n))),
        }
    )
