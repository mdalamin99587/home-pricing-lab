"""Read the true parameters from the YAML file and check that they make sense."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class HomeValue:
    base_value: float
    sqft_median: float
    sqft_log_sd: float
    size_elasticity: float
    age_effect: float
    age_max: int
    hidden_quality_sd: float


@dataclass(frozen=True)
class Zone:
    share: float
    value: float
    buyers: float
    premium: float


@dataclass(frozen=True)
class ListPrice:
    base_premium: float
    quality_passthrough: float
    unusual_size_premium: float
    n_analysts: int
    analyst_style_sd: float
    noise_sd: float
    sorting_on_quality: float = 0.0


@dataclass(frozen=True)
class Buyers:
    arrivals_per_week: float
    season_strength: float
    season_peak_week: int
    unusual_size_effect: float


@dataclass(frozen=True)
class Demand:
    buy_probability_at_value: float
    price_elasticity: float


@dataclass(frozen=True)
class PriceCuts:
    first_cut_week: int
    weekly_chance: float
    cut_size: float


@dataclass(frozen=True)
class HoldingCost:
    annual_financing_rate: float
    annual_tax_insurance_rate: float
    fixed_weekly_cost: float


@dataclass(frozen=True)
class SimulationConfig:
    """All true parameters in one place. frozen=True means nobody can edit them by accident."""

    seed: int
    n_homes: int
    max_weeks: int
    home_value: HomeValue
    zones: dict[str, Zone]
    list_price: ListPrice
    buyers: Buyers
    demand: Demand
    price_cuts: PriceCuts
    holding_cost: HoldingCost

    def __post_init__(self) -> None:
        _require(self.n_homes > 0, "n_homes must be positive")
        _require(self.max_weeks > 0, "max_weeks must be positive")
        _require(self.home_value.base_value > 0, "base_value must be positive")
        _require(self.home_value.hidden_quality_sd >= 0, "hidden_quality_sd cannot be negative")
        total_share = sum(zone.share for zone in self.zones.values())
        _require(abs(total_share - 1) < 1e-9, f"zone shares must add up to 1, got {total_share}")
        _require(self.list_price.n_analysts > 1, "need at least 2 analysts")
        _require(
            0 <= self.list_price.sorting_on_quality <= 1,
            "sorting_on_quality must be between 0 and 1",
        )
        _require(self.buyers.arrivals_per_week > 0, "arrivals_per_week must be positive")
        _require(
            0 < self.demand.buy_probability_at_value < 1,
            "buy_probability_at_value must be between 0 and 1",
        )
        _require(self.demand.price_elasticity < 0, "price_elasticity must be negative")
        _require(0 <= self.price_cuts.weekly_chance <= 1, "weekly_chance must be between 0 and 1")
        _require(0 <= self.price_cuts.cut_size < 1, "cut_size must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def config_from_dict(raw: dict[str, Any]) -> SimulationConfig:
    """Turn a plain dictionary into a checked SimulationConfig."""
    return SimulationConfig(
        seed=raw["seed"],
        n_homes=raw["n_homes"],
        max_weeks=raw["max_weeks"],
        home_value=HomeValue(**raw["home_value"]),
        zones={name: Zone(**values) for name, values in raw["zones"].items()},
        list_price=ListPrice(**raw["list_price"]),
        buyers=Buyers(**raw["buyers"]),
        demand=Demand(**raw["demand"]),
        price_cuts=PriceCuts(**raw["price_cuts"]),
        holding_cost=HoldingCost(**raw["holding_cost"]),
    )


def load_config(path: str | Path) -> SimulationConfig:
    """Read the YAML file from disk."""
    with open(path, encoding="utf-8") as file:
        return config_from_dict(yaml.safe_load(file))
