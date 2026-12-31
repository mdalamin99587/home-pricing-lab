"""Tests for the parameter file."""

from __future__ import annotations

import copy

import pytest

from home_pricing_lab.config import config_from_dict


def test_round_trip(config):
    """Turning the config into a dictionary and back changes nothing."""
    assert config_from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    ("section", "key", "bad_value", "message"),
    [
        (None, "n_homes", 0, "n_homes"),
        (None, "max_weeks", 0, "max_weeks"),
        ("demand", "price_elasticity", 2.0, "price_elasticity"),
        ("demand", "buy_probability_at_value", 1.5, "buy_probability_at_value"),
        ("price_cuts", "weekly_chance", 1.2, "weekly_chance"),
        ("price_cuts", "cut_size", 1.0, "cut_size"),
        ("buyers", "arrivals_per_week", 0, "arrivals_per_week"),
        ("list_price", "n_analysts", 1, "analysts"),
        ("home_value", "hidden_quality_sd", -0.1, "hidden_quality_sd"),
    ],
)
def test_bad_values_are_rejected(config, section, key, bad_value, message):
    raw = copy.deepcopy(config.to_dict())
    target = raw if section is None else raw[section]
    target[key] = bad_value
    with pytest.raises(ValueError, match=message):
        config_from_dict(raw)


def test_zone_shares_must_add_to_one(config):
    raw = copy.deepcopy(config.to_dict())
    raw["zones"]["Center"]["share"] += 0.1
    with pytest.raises(ValueError, match="shares"):
        config_from_dict(raw)
