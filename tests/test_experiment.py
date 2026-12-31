"""Tests for the A/B test: sample size, CUPED, groups and the full Step 5 run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from home_pricing_lab.experiment import (
    assign,
    cuped,
    difference_in_means,
    effect_by_group,
    equal_effects_p_value,
    holm,
    homes_needed,
    sample_ratio_p_value,
)
from home_pricing_lab.optimizer import load_optimizer_settings
from home_pricing_lab.reports import read_yaml
from home_pricing_lab.simulate import simulate_market
from home_pricing_lab.step3 import true_demand_model
from home_pricing_lab.step5 import run_step5

PROJECT = Path(__file__).resolve().parents[1]


def test_sample_size_by_hand():
    # Per group: 2 * (1.96 + 0.8416)^2 * sd^2 / effect^2 = 15.698 * 100 = 1569.8.
    assert homes_needed(10, 1, 0.05, 0.80) == pytest.approx(2 * 1569.8, abs=2)


def test_cuped_and_effect_size_change_the_sample():
    base = homes_needed(38_000, 2500, 0.05, 0.8)
    assert homes_needed(38_000, 2500, 0.05, 0.8, r_squared=0.5) == pytest.approx(base / 2, abs=1)
    assert homes_needed(38_000, 1250, 0.05, 0.8) == pytest.approx(4 * base, abs=4)
    assert homes_needed(38_000, 2500, 0.05, 0.8, treated_share=0.1) > base


@pytest.mark.parametrize(
    "bad",
    [{"sd": 0}, {"smallest_effect": 0}, {"power": 1.0}, {"r_squared": 1.0}],
)
def test_sample_size_rejects_bad_inputs(bad):
    good = {"sd": 1.0, "smallest_effect": 0.1, "significance": 0.05, "power": 0.8}
    with pytest.raises(ValueError):
        homes_needed(**{**good, **bad})


def test_planned_power_is_reached():
    n, rng, found = homes_needed(1, 0.2, 0.05, 0.8), np.random.default_rng(0), 0
    for _ in range(1000):
        treated = assign(n, 0.5, rng)
        found += difference_in_means(rng.normal(size=n) + 0.2 * treated, treated).p_value < 0.05
    assert found / 1000 == pytest.approx(0.80, abs=0.05)


def test_assignment_and_sample_ratio():
    treated = assign(1000, 0.3, np.random.default_rng(0))
    assert treated.sum() == 300
    assert sample_ratio_p_value(treated, 0.3) > 0.99
    assert sample_ratio_p_value(treated, 0.5) < 1e-6


def test_difference_in_means_by_hand():
    effect = difference_in_means(
        np.array([3.0, 5.0, 1.0, 1.0]), np.array([True, True, False, False])
    )
    assert effect.effect == 3.0
    assert effect.standard_error == pytest.approx(1.0)
    with pytest.raises(ValueError, match="2 homes"):
        difference_in_means(np.ones(3), np.array([True, False, False]))


def test_cuped_keeps_the_effect_and_cuts_the_noise():
    rng = np.random.default_rng(1)
    covariate = rng.normal(size=20_000)
    treated = assign(20_000, 0.5, rng)
    outcome = 2 * covariate + rng.normal(size=20_000) + 0.5 * treated
    raw = difference_in_means(outcome, treated)
    adjusted = difference_in_means(cuped(outcome, covariate, treated), treated)
    assert abs(adjusted.effect - 0.5) < 4 * adjusted.standard_error
    # The covariate explains 80% of the variance, so the error falls to sqrt(0.2) of raw.
    assert adjusted.standard_error / raw.standard_error == pytest.approx(np.sqrt(0.2), abs=0.02)


def test_cuped_with_a_useless_covariate_changes_little():
    rng = np.random.default_rng(2)
    outcome, treated = rng.normal(size=5000), assign(5000, 0.5, rng)
    raw = difference_in_means(outcome, treated)
    adjusted = difference_in_means(cuped(outcome, rng.normal(size=5000), treated), treated)
    assert adjusted.standard_error == pytest.approx(raw.standard_error, rel=0.01)
    with pytest.raises(ValueError, match="does not vary"):
        cuped(outcome, np.ones(5000), treated)


def test_group_effects():
    rng = np.random.default_rng(3)
    group = pd.Series(rng.choice(["a", "b"], 8000)).astype("category")
    treated = assign(8000, 0.5, rng)
    different = rng.normal(size=8000) + treated * np.where(group == "a", 0.0, 1.0)
    table = effect_by_group(different, treated, group)
    assert table["homes"].sum() == 8000
    assert equal_effects_p_value(table) < 1e-6
    same = effect_by_group(rng.normal(size=8000) + treated, treated, group)
    assert equal_effects_p_value(same) > 0.001


def test_holm_by_hand():
    # Sorted: 0.01 * 3 = 0.03, then 0.02 * 2 = 0.04, then 0.5 * 1.
    assert holm({"a": 0.5, "b": 0.01, "c": 0.02}) == pytest.approx({"a": 0.5, "b": 0.03, "c": 0.04})


def test_full_run_on_a_small_market(config):
    small = replace(config, n_homes=4000)
    market = simulate_market(small)
    model = true_demand_model(small, market.truth_analysts["analyst_style"].to_numpy())
    settings = load_optimizer_settings(PROJECT / "config" / "optimizer.yaml", small.holding_cost)
    experiment = read_yaml(PROJECT / "config" / "experiment.yaml")
    experiment["checks"] = {"repeated_tests": 20, "truth_repeats": 5}
    experiment["design"]["smallest_effect"] = 4000
    results = run_step5(market, model, small, settings, experiment)

    assert results.plan.homes_with_cuped < results.plan.homes_without_cuped
    assert results.sample_ratio_p > 0.5
    estimates = results.estimates.set_index("method")
    assert (
        estimates.loc["With CUPED", "standard_error"]
        < estimates.loc["Difference in means", "standard_error"]
    )
    gap = abs(estimates.loc["With CUPED", "effect"] - results.true_effect)
    assert gap < 4 * estimates.loc["With CUPED", "standard_error"]
    assert results.groups["true_effect"].notna().all()
    assert results.repeated["power_cuped"] >= results.repeated["false_alarms_cuped"]
