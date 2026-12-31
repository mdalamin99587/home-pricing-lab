"""Tests for the elasticity estimators. All data are simulated."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from home_pricing_lab.demand import (
    DemandModel,
    _RandomQualityPoisson,
    all_estimates,
    cross_fit_residuals,
    demand_table,
    double_ml,
    joint_f_statistic,
    leave_one_out_style,
    poisson_estimate,
    ratio_elasticity,
    simple_demand_model,
    structural_model,
)
from home_pricing_lab.reports import load_demand_model, save_demand_model
from home_pricing_lab.simulate import simulate_market
from home_pricing_lab.step3 import (
    average_sale_probability,
    repeat_on_new_markets,
    summarize_repeats,
    true_demand_model,
)


@pytest.fixture(scope="module")
def big_config(config):
    return replace(config, n_homes=12_000, seed=11)


@pytest.fixture(scope="module")
def big_market(big_config):
    return simulate_market(big_config)


@pytest.fixture(scope="module")
def data(big_market):
    return demand_table(big_market)


@pytest.fixture(scope="module")
def fitted(data):
    return all_estimates(data, n_folds=3, seed=0)


@pytest.fixture(scope="module")
def truth(big_config, big_market):
    return true_demand_model(big_config, big_market.truth_analysts["analyst_style"].to_numpy())


# --- The data an estimator may see --------------------------------------------


def test_the_answer_key_is_not_in_the_table(data):
    assert {"hidden_quality", "true_value", "analyst_style"}.isdisjoint(data.columns)


# --- The main claim -----------------------------------------------------------


def test_naive_methods_miss_and_the_fixes_recover_the_truth(fitted, big_config):
    table = fitted[0].set_index("method")
    true = big_config.demand.price_elasticity
    for method in ("naive", "controls", "double_ml"):
        assert table.loc[method, "elasticity"] > true + 4, method  # far too close to zero
        assert table.loc[method, "low"] > true, method
    for method in ("double_ml_iv", "structural"):
        gap = abs(table.loc[method, "elasticity"] - true)
        assert gap < 3.5 * table.loc[method, "standard_error"], method


def test_structural_model_is_more_precise_than_iv(fitted):
    table = fitted[0].set_index("method")
    assert (
        table.loc["structural", "standard_error"]
        < 0.5 * table.loc["double_ml_iv", "standard_error"]
    )


def test_structural_model_finds_the_other_parameters(fitted, truth):
    model = fitted[1]
    assert model.quality_signal == pytest.approx(truth.quality_signal, abs=0.08)
    assert model.quality_sd == pytest.approx(truth.quality_sd, abs=0.008)
    assert model.signal_sd == pytest.approx(truth.signal_sd, rel=0.05)
    assert model.log_size_squared == pytest.approx(truth.log_size_squared, abs=0.35)
    for zone, effect in truth.zone_effects.items():
        assert model.zone_effects[zone] == pytest.approx(effect, abs=0.15)
    for week in (0, 13, 26, 39):
        ours = model.base_rate("East", 1800, np.array([week]))
        assert ours == pytest.approx(truth.base_rate("East", 1800, np.array([week])), rel=0.15)


def test_no_endogeneity_means_no_bias(big_config):
    """Turn hidden quality off. Then the simple method is right, as it should be."""
    clean = replace(big_config, home_value=replace(big_config.home_value, hidden_quality_sd=0.0))
    table = demand_table(simulate_market(clean))
    estimate = poisson_estimate(table[table["week_on_market"] == 1], with_controls=True)
    assert abs(estimate.elasticity - clean.demand.price_elasticity) < 4 * estimate.standard_error


def test_iv_fails_when_analysts_are_not_random(big_config):
    """The honest limit: the fix needs random assignment."""
    price = replace(big_config.list_price, sorting_on_quality=0.5)
    table = demand_table(simulate_market(replace(big_config, list_price=price)))
    week1 = table[table["week_on_market"] == 1]
    result = double_ml(week1, n_folds=3, seed=0).with_instrument
    assert result.elasticity > big_config.demand.price_elasticity + 3


# --- The pieces ---------------------------------------------------------------


def test_leave_one_out_style_by_hand():
    style = leave_one_out_style(np.array([1.0, 2.0, 6.0, 5.0, 7.0]), np.array([0, 0, 0, 1, 1]))
    np.testing.assert_allclose(style, [4.0, 3.5, 1.5, 7.0, 5.0])
    with pytest.raises(ValueError, match="2 homes"):
        leave_one_out_style(np.array([1.0]), np.array([0]))


def test_ratio_elasticity_equals_ols_slope_over_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = 10 - 3 * x + rng.normal(size=500)
    x_left, y_left = x - x.mean(), y - y.mean()
    result = ratio_elasticity("test", y, y_left, x_left, x_left, None)
    assert result.elasticity == pytest.approx(np.polyfit(x, y, 1)[0] / y.mean())
    assert result.low < result.elasticity < result.high


def test_first_stage_f_is_small_when_analysts_do_nothing():
    rng = np.random.default_rng(1)
    analyst = rng.integers(0, 20, 4000)
    noise = rng.normal(size=4000)
    assert joint_f_statistic(noise, analyst) < 3
    assert joint_f_statistic(noise + 0.5 * analyst, analyst) > 100


def test_cross_fitting_removes_a_known_curve():
    rng = np.random.default_rng(2)
    x = pd.DataFrame({"x": rng.uniform(-2, 2, 4000)})
    noise = rng.normal(0, 0.1, 4000)
    left_over = cross_fit_residuals(pd.Series(np.sin(3 * x["x"]) + noise), x, 5, 0)
    assert np.corrcoef(left_over, noise)[0, 1] > 0.9


def test_likelihood_gradient_matches_numbers():
    rng = np.random.default_rng(3)
    x = np.column_stack([rng.normal(size=60), np.ones(60)])
    model = _RandomQualityPoisson(x, rng.poisson(0.5, 60), np.arange(0, 60, 3), nodes=10)
    theta = np.array([0.3, -0.7, -0.5])
    _, gradient = model.negative(theta)
    step = 1e-6
    numeric = [
        (model.negative(theta + step * e)[0] - model.negative(theta - step * e)[0]) / (2 * step)
        for e in np.eye(3)
    ]
    np.testing.assert_allclose(gradient, numeric, atol=1e-7)


def test_beliefs_about_quality(truth, big_config):
    """Knowing more always leaves less uncertainty, and nothing known gives the full spread."""
    _, nothing = truth.beliefs_about_quality(None)
    mean, price_only = truth.beliefs_about_quality(0.05, analyst_known=False)
    better_mean, price_and_name = truth.beliefs_about_quality(0.05, analyst_known=True)
    assert nothing == pytest.approx(big_config.home_value.hidden_quality_sd)
    assert price_and_name < price_only < nothing
    assert 0 < mean < better_mean < 0.05


def test_beliefs_match_the_simulated_homes(big_market, truth):
    """Compare the belief formula with the real relation in the answer key."""
    homes = big_market.listings.merge(big_market.truth_homes, on="home_id")
    log_price = np.log(homes["first_list_price"] / homes["predicted_value"])
    surprise = [
        truth.price_surprise(z, s, p, a)
        for z, s, p, a in zip(
            homes["zone"], homes["sqft"], log_price, homes["analyst_id"], strict=True
        )
    ]
    slope, _ = np.polyfit(surprise, homes["hidden_quality"], 1)
    mean, sd = truth.beliefs_about_quality(np.array(surprise))
    assert slope == pytest.approx(truth.quality_signal, abs=0.02)
    assert np.std(homes["hidden_quality"] - mean) == pytest.approx(sd, rel=0.03)


def test_unknown_zone_is_rejected(truth):
    with pytest.raises(ValueError, match="unknown zone"):
        truth.base_rate("Moon", 1800, np.array([1]))


def test_model_survives_saving(fitted, tmp_path):
    save_demand_model(tmp_path / "model.json", fitted[1])
    assert "SIMULATED" in (tmp_path / "model.json").read_text("utf-8")
    assert load_demand_model(tmp_path / "model.json") == fitted[1]
    assert isinstance(fitted[1], DemandModel)


def test_demand_curves(big_market, truth, data):
    homes = big_market.listings.head(300)
    prices = np.log([0.95, 1.0, 1.1])
    true_curve = average_sale_probability(truth, homes, prices, weeks=4)
    simple_curve = average_sale_probability(simple_demand_model(data), homes, prices, weeks=4)
    assert (np.diff(true_curve) < 0).all()
    drop = lambda curve: curve[0] / curve[-1]  # noqa: E731
    assert drop(true_curve) > 1.5 * drop(simple_curve)


def test_structural_model_needs_different_analysts(data):
    same = data.assign(analyst_id=0)
    same.loc[same["home_id"] % 2 == 0, "analyst_id"] = 1  # two analysts, assigned by a coin
    same["log_first_price"] = 0.0
    with pytest.raises(ValueError, match="no instrument"):
        structural_model(same)


# --- Repeating on many markets ------------------------------------------------


def test_repeats_and_summary(config):
    repeats = repeat_on_new_markets(replace(config, n_homes=3000), [1, 2], n_folds=2, workers=1)
    assert set(repeats["seed"]) == {1, 2}
    assert len(repeats) == 10
    summary = summarize_repeats(repeats, truth=-15.0)
    assert (summary["markets"] == 2).all()


def test_summary_by_hand():
    repeats = pd.DataFrame(
        {
            "method": ["a", "a"],
            "elasticity": [-4.0, -6.0],
            "standard_error": [1.0, 1.0],
            "low": [-6.0, -8.0],
            "high": [-2.0, -5.5],
        }
    )
    row = summarize_repeats(repeats, truth=-5.0).iloc[0]
    assert row["bias"] == 0
    assert row["coverage_95"] == 0.5
