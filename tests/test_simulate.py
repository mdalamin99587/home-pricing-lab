"""Tests for the simulated market."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from home_pricing_lab.simulate import (
    buy_probability,
    expected_arrivals,
    save_market,
    simulate_market,
    unusual_size,
    weekly_holding_cost,
    weekly_sale_probability,
)

# --- Formulas, checked by hand ------------------------------------------------


def test_buy_probability_at_true_value(config):
    result = buy_probability(np.array([400_000.0]), np.array([400_000.0]), config)
    assert result[0] == pytest.approx(config.demand.buy_probability_at_value)


def test_one_percent_higher_price_moves_demand_by_the_elasticity(config):
    value = np.array([400_000.0])
    base = buy_probability(value, value, config)
    higher = buy_probability(value * 1.01, value, config)
    slope = np.log(higher / base) / np.log(1.01)
    assert slope[0] == pytest.approx(config.demand.price_elasticity)


def test_buy_probability_never_passes_one(config):
    result = buy_probability(np.array([1.0]), np.array([400_000.0]), config)
    assert result[0] == 1.0


def test_weekly_sale_probability_by_hand():
    # 10 visits and a 5% chance each give 0.5 willing buyers, so 1 - exp(-0.5).
    result = weekly_sale_probability(np.array([10.0]), np.array([0.05]))
    assert result[0] == pytest.approx(0.393469, abs=1e-6)


def test_weekly_holding_cost_by_hand(config):
    # 520,000 * 0.14 / 52 = 1,400, plus 100 fixed.
    assert weekly_holding_cost(np.array([520_000.0]), config)[0] == pytest.approx(1500.0)


def test_unusual_size_is_zero_for_a_typical_home(config):
    typical = np.array([config.home_value.sqft_median])
    assert unusual_size(typical, config)[0] == 0


# --- Shape of the data --------------------------------------------------------


def test_same_seed_gives_same_data(config, market):
    again = simulate_market(config)
    pd.testing.assert_frame_equal(market.weekly, again.weekly)
    pd.testing.assert_frame_equal(market.listings, again.listings)


def test_new_seed_gives_new_data(config, market):
    other = simulate_market(replace(config, seed=config.seed + 1))
    assert not np.allclose(market.listings["first_list_price"], other.listings["first_list_price"])


def test_no_missing_values_except_unsold_prices(market):
    listings = market.listings
    assert market.weekly.notna().all().all()
    assert listings.drop(columns="sale_price").notna().all().all()
    assert (listings["sale_price"].isna() == (listings["sold"] == 0)).all()


def test_answer_key_is_not_in_the_analyst_data(market):
    secret = {"hidden_quality", "true_value", "analyst_style"}
    assert secret.isdisjoint(market.listings.columns)
    assert secret.isdisjoint(market.weekly.columns)


# --- Rules of the market ------------------------------------------------------


def test_a_home_sells_once_and_then_leaves(config, market):
    by_home = market.weekly.groupby("home_id")
    assert by_home["sold"].sum().max() == 1
    # If a home sold, the sale is in its last row.
    assert (by_home["sold"].last() == by_home["sold"].max()).all()
    # If it did not sell, we followed it to the end.
    unsold = market.listings["sold"] == 0
    assert unsold.any()
    assert (market.listings.loc[unsold, "weeks_on_market"] == config.max_weeks).all()


def test_weeks_have_no_gaps(market):
    by_home = market.weekly.groupby("home_id")["week_on_market"]
    assert (by_home.min() == 1).all()
    assert (by_home.max() == by_home.size()).all()


def test_sale_needs_an_offer_and_offers_need_visits(market):
    weekly = market.weekly
    assert ((weekly["offers"] >= 1) == (weekly["sold"] == 1)).all()
    assert (weekly["offers"] <= weekly["visits"]).all()


def test_price_cuts_follow_the_rule(config, market):
    weekly = market.weekly
    cuts = config.price_cuts
    assert (weekly.loc[weekly["week_on_market"] < cuts.first_cut_week, "price_cut"] == 0).all()
    ratio = weekly["list_price"] / weekly.groupby("home_id")["list_price"].shift()
    expected = 1 - cuts.cut_size * weekly["price_cut"]
    later_weeks = weekly["week_on_market"] > 1
    np.testing.assert_allclose(ratio[later_weeks], expected[later_weeks])


# --- The data match the true parameters ---------------------------------------


@pytest.fixture(scope="module")
def answer_key(config, market):
    """Weekly data joined with the truth. Only tests may do this."""
    data = market.weekly.merge(market.listings[["home_id", "zone", "sqft"]], on="home_id")
    data = data.merge(market.truth_homes, on="home_id")
    data["arrivals"] = expected_arrivals(
        data["zone"].map({name: zone.buyers for name, zone in config.zones.items()}).to_numpy(),
        unusual_size(data["sqft"].to_numpy(), config),
        data["calendar_week"].to_numpy(),
        config,
    )
    data["buy_prob"] = buy_probability(
        data["list_price"].to_numpy(), data["true_value"].to_numpy(), config
    )
    return data


def test_visits_match_expected_arrivals(answer_key):
    standard_error = np.sqrt(answer_key["arrivals"].sum())
    gap = answer_key["visits"].sum() - answer_key["arrivals"].sum()
    assert abs(gap) < 4 * standard_error


def test_sales_match_the_sale_probability(answer_key):
    p = weekly_sale_probability(answer_key["arrivals"], answer_key["buy_prob"])
    standard_error = np.sqrt((p * (1 - p)).sum())
    assert abs(answer_key["sold"].sum() - p.sum()) < 4 * standard_error


def test_probability_cap_is_never_reached(answer_key):
    """If the cap were reached, the elasticity would not be constant."""
    assert answer_key["buy_prob"].max() < 1


def test_true_elasticity_is_in_the_data(config, answer_key):
    """With the answer key in hand, a Poisson regression finds the true elasticity."""
    log_ratio = np.log(answer_key["list_price"] / answer_key["true_value"])
    fit = sm.GLM(
        answer_key["offers"],
        sm.add_constant(log_ratio.rename("log_ratio")),
        family=sm.families.Poisson(),
        offset=np.log(answer_key["arrivals"]),
    ).fit()
    gap = abs(fit.params["log_ratio"] - config.demand.price_elasticity)
    assert fit.bse["log_ratio"] < 0.3
    assert gap < 4 * fit.bse["log_ratio"]


# --- The problem we want to solve in Step 3 is really there -------------------


def test_hidden_quality_raises_the_list_price(market):
    premium = np.log(market.listings["first_list_price"] / market.listings["predicted_value"])
    assert np.corrcoef(premium, market.truth_homes["hidden_quality"])[0, 1] > 0.4


def test_analysts_are_unrelated_to_hidden_quality(market):
    """Random assignment: analyst averages of quality differ only by chance (F test)."""
    data = market.truth_homes.assign(analyst=market.listings["analyst_id"].astype("category"))
    dummies = pd.get_dummies(data["analyst"], drop_first=True, dtype=float)
    fit = sm.OLS(data["hidden_quality"], sm.add_constant(dummies)).fit()
    assert fit.f_pvalue > 0.001


def test_analysts_move_the_list_price(market):
    """The instrument is strong: a first stage F far above 10."""
    premium = np.log(market.listings["first_list_price"] / market.listings["predicted_value"])
    dummies = pd.get_dummies(market.listings["analyst_id"], drop_first=True, dtype=float)
    dummies.columns = dummies.columns.astype(str)
    assert sm.OLS(premium, sm.add_constant(dummies)).fit().fvalue > 10


# --- Saving -------------------------------------------------------------------


def test_saved_files(config, market, tmp_path):
    save_market(market, config, tmp_path)
    assert len(pd.read_csv(tmp_path / "listings.csv")) == config.n_homes
    assert len(pd.read_csv(tmp_path / "weekly.csv")) == len(market.weekly)
    record = json.loads((tmp_path / "truth" / "true_parameters.json").read_text("utf-8"))
    assert "SIMULATED" in record["label"]
    assert record["parameters"] == config.to_dict()
