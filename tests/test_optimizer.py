"""Tests for the price optimizer."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from home_pricing_lab.optimizer import (
    Economics,
    Home,
    Limits,
    PricePolicy,
    Problem,
    _evaluate,
    evaluate_plan,
    load_optimizer_settings,
    make_problem,
    optimize_plan,
    realized_profit,
    recommend,
)
from home_pricing_lab.simulate import add_outcomes, simulate_market, simulate_weeks
from home_pricing_lab.step3 import true_demand_model
from home_pricing_lab.step4 import compare_policies, draw_new_homes, example_plans, sensitivity

PROJECT = Path(__file__).resolve().parents[1]
WEEKS = 26


@pytest.fixture(scope="module")
def settings(config):
    return load_optimizer_settings(PROJECT / "config" / "optimizer.yaml", config.holding_cost)


@pytest.fixture(scope="module")
def styles(market):
    return market.truth_analysts["analyst_style"].to_numpy()


@pytest.fixture(scope="module")
def model(config, styles):
    return true_demand_model(config, styles)


@pytest.fixture(scope="module")
def home():
    return Home(predicted_value=400_000, zone="East", sqft=1800, list_week=16)


@pytest.fixture(scope="module")
def problem(home, model, settings):
    return make_problem(home, model, settings)[0]


# --- The math -----------------------------------------------------------------


def test_one_week_by_hand():
    """One week, quality known: sell with chance 1 - exp(-rate), else liquidate."""
    simple = Problem(np.array([0.5]), -10.0, 1e-9, 0.01, 0.0, 0.1, 0.0)
    result = evaluate_plan(np.array([0.0]), simple)
    chance = 1 - np.exp(-0.5)
    assert result.expected_proceeds == pytest.approx(chance * 0.99 + (1 - chance) * 0.89)
    assert result.sold_by_week[0] == pytest.approx(chance)
    assert result.expected_weeks == 1.0


def test_gradient_matches_numbers(problem):
    prices = np.linspace(0.08, -0.05, WEEKS)
    _, gradient = _evaluate(prices, problem)
    step = 1e-6
    numeric = [
        (
            _evaluate(prices + step * e, problem)[0].objective
            - _evaluate(prices - step * e, problem)[0].objective
        )
        / (2 * step)
        for e in np.eye(WEEKS)
    ]
    np.testing.assert_allclose(gradient, numeric, atol=1e-7)


def test_formula_matches_the_simulator(home, problem, model, config, settings):
    """The exact formula and 20,000 simulated sales of the same home must agree."""
    n = 20_000
    small = replace(config, n_homes=n)
    listings = draw_new_homes(small, np.zeros(config.list_price.n_analysts), n, 5).listings.assign(
        zone=home.zone, sqft=home.sqft, list_week=home.list_week, predicted_value=400_000.0
    )
    rng = np.random.default_rng(0)
    quality = rng.normal(0, config.home_value.hidden_quality_sd, n)
    prices = np.linspace(0.06, -0.04, WEEKS)
    plan = np.tile(400_000 * np.exp(prices), (n, 1))
    value = 400_000 * np.exp(quality)
    sold = add_outcomes(listings, simulate_weeks(listings, value, small, rng, plan), small)
    profit = realized_profit(sold, value, settings.economics)
    exact = evaluate_plan(prices, problem)
    purchase = settings.economics.purchase_price_share * 400_000
    error = profit.std() / np.sqrt(n)
    assert abs(profit.mean() - (400_000 * exact.expected_proceeds - purchase)) < 4 * error
    assert profit.std() == pytest.approx(400_000 * exact.risk, rel=0.03)
    assert sold["weeks_on_market"].mean() == pytest.approx(exact.expected_weeks, rel=0.03)


# --- The best plan ------------------------------------------------------------


def test_short_problem_matches_a_full_search(problem, settings):
    """Two weeks: try every price on a fine grid and compare."""
    short = replace(problem, base_rate=problem.base_rate[:2])
    limits = replace(settings.limits, max_weeks=2, max_weekly_cut=0.2)
    ours = optimize_plan(short, limits)
    grid = np.linspace(limits.lowest_list_price, limits.highest_list_price, 161)
    best = max(
        evaluate_plan(np.array([a, b]), short).objective
        for a in grid
        for b in grid
        if a + np.log(0.8) <= b <= a
    )
    assert ours.objective >= best - 1e-9
    assert ours.objective == pytest.approx(best, abs=1e-5)


def test_no_nearby_plan_is_better(problem, settings):
    ours = optimize_plan(problem, settings.limits)
    rng = np.random.default_rng(1)
    for _ in range(300):
        other = np.minimum.accumulate(ours.log_prices + np.cumsum(rng.normal(0, 0.004, WEEKS)))
        assert evaluate_plan(other, problem).objective <= ours.objective + 1e-7


def test_plan_respects_the_limits(problem, settings):
    prices = optimize_plan(problem, settings.limits).log_prices
    limits = settings.limits
    assert limits.lowest_list_price <= prices[0] <= limits.highest_list_price
    cuts = 1 - np.exp(np.diff(prices))
    assert (cuts >= -1e-9).all()
    assert (cuts <= limits.max_weekly_cut + 1e-9).all()


def test_learning_is_why_prices_fall(problem, settings):
    """With no season, a long horizon and known quality, there is little reason to cut."""
    flat = replace(problem, base_rate=np.full(100, 0.12), risk_aversion=0.0)
    limits = replace(settings.limits, max_weeks=100)
    known = optimize_plan(replace(flat, quality_sd=1e-9), limits).log_prices
    unknown = optimize_plan(flat, limits).log_prices
    assert known[0] - known[20] < 0.01
    assert unknown[0] - unknown[20] > 0.04


@pytest.mark.parametrize(
    ("change", "direction"),
    [
        ({"elasticity": 1.2}, -1),  # more sensitive buyers: lower price
        ({"base_rate": 1.3}, 1),  # more buyers: higher price
        ({"holding_share": 1.5}, -1),  # waiting costs more: lower price
        ({"risk_aversion": 5.0}, -1),  # more afraid of risk: lower price
    ],
)
def test_price_moves_the_right_way(problem, settings, change, direction):
    (name, factor), *_ = change.items()
    other = replace(problem, **{name: getattr(problem, name) * factor})
    before = optimize_plan(problem, settings.limits).log_prices[0]
    after = optimize_plan(other, settings.limits).log_prices[0]
    assert np.sign(after - before) == direction


# --- Homes and policies -------------------------------------------------------


def test_a_high_analyst_price_raises_our_price(home, model, settings):
    without = recommend(home, model, settings)
    higher = recommend(replace(home, analyst_price=460_000, analyst_id=3), model, settings)
    assert higher.best_guess_of_value > without.best_guess_of_value
    assert higher.list_prices[0] > without.list_prices[0]
    assert higher.profit_risk < without.profit_risk * 1.1


@pytest.mark.parametrize(
    "bad",
    [{"predicted_value": 0}, {"sqft": -1}, {"list_week": 52}, {"analyst_price": -5}],
)
def test_bad_homes_are_rejected(home, bad):
    with pytest.raises(ValueError):
        replace(home, **bad)


def test_bad_settings_are_rejected(settings, config):
    with pytest.raises(ValueError):
        Limits(0, -0.1, 0.1, 0.05)
    with pytest.raises(ValueError):
        Limits(10, 0.2, 0.1, 0.05)
    with pytest.raises(ValueError):
        Economics(0.9, 1.5, 0.1, config.holding_cost)
    with pytest.raises(ValueError):
        replace(settings, risk_aversion=-1.0)


def test_fast_policy_matches_the_exact_answer(config, styles, model, settings):
    """The grid with interpolation must be close to solving each home exactly."""
    homes = draw_new_homes(config, styles, 1500, 3).listings
    fast = PricePolicy(model, settings).plan(homes)
    for i in range(0, 1500, 150):
        row = homes.iloc[i]
        exact = recommend(
            Home(
                row["predicted_value"],
                row["zone"],
                row["sqft"],
                int(row["list_week"]),
                row["first_list_price"],
                int(row["analyst_id"]),
            ),
            model,
            settings,
        )
        np.testing.assert_allclose(fast[i, :15], exact.list_prices[:15], rtol=0.01)


def test_realized_profit_by_hand(market, settings):
    listings = market.listings.head(2).assign(
        predicted_value=100_000.0, weeks_on_market=[2, 26], sold=[1, 0], sale_price=[110_000, None]
    )
    profit = realized_profit(listings, np.array([100_000.0, 90_000.0]), settings.economics)
    weekly = 100_000 * 0.14 / 52 + 100
    assert profit[0] == pytest.approx(110_000 * 0.98 - 2 * weekly - 93_000)
    assert profit[1] == pytest.approx(90_000 * 0.9 * 0.98 - 26 * weekly - 93_000)


def test_price_plan_needs_the_right_shape(market, config):
    with pytest.raises(ValueError, match="price_plan"):
        simulate_weeks(
            market.listings,
            market.truth_homes["true_value"].to_numpy(),
            config,
            np.random.default_rng(0),
            np.ones((3, 3)),
        )


def test_simulated_homes_follow_the_plan(config, styles):
    homes = draw_new_homes(config, styles, 200, 9)
    first = homes.listings["predicted_value"].to_numpy()[:, None]
    plan = first * np.linspace(1.05, 0.95, config.max_weeks)
    weekly = simulate_weeks(
        homes.listings,
        homes.true_value,
        replace(config, n_homes=200),
        np.random.default_rng(0),
        plan,
    )
    expected = plan[weekly["home_id"], weekly["week_on_market"] - 1]
    np.testing.assert_allclose(weekly["list_price"], expected)


def test_better_models_earn_more(config, styles, model, settings, market):
    from home_pricing_lab.demand import demand_table, simple_demand_model

    homes = draw_new_homes(config, styles, 3000, 21)
    models = {
        "naive": simple_demand_model(demand_table(market)),
        "structural": model,
        "truth": model,
    }
    table = compare_policies(homes, models, config, settings, repeats=3, seed=1).set_index("policy")
    gain = table["gain_over_analysts"]
    assert gain["Analysts"] == 0
    assert gain["Optimizer, naive elasticity"] < 0
    assert (
        gain["Optimizer, structural model and analyst price"]
        > gain["Optimizer, structural model and analyst price, no cuts"]
        > 0
    )


def test_sensitivity_table(home, model, settings):
    table = sensitivity(home, model, settings).set_index("case")
    assert table.loc["Base case", "profit_lost_if_wrong"] == pytest.approx(0, abs=0.01)
    assert (table["profit_lost_if_wrong"] >= -0.01).all()
    assert (
        table.loc["Holding cost 50% higher", "expected_weeks"]
        < table.loc["Base case", "expected_weeks"]
    )


def test_example_plans(home, model, settings):
    table = example_plans({"a": home}, model, settings)
    assert len(table) == settings.limits.max_weeks
    assert table["price"].is_monotonic_decreasing
    assert table["still_unsold"].iloc[0] == 1


def test_analyst_styles_must_match(config):
    with pytest.raises(ValueError, match="one style per analyst"):
        draw_new_homes(config, np.zeros(3), 100, 1)


def test_default_market_is_unchanged_by_new_options(config, market):
    """The options for Steps 3 and 4 are off by default and do not move the Step 1 data."""
    assert config.list_price.sorting_on_quality == 0
    again = simulate_market(config)
    assert again.listings.equals(market.listings)
