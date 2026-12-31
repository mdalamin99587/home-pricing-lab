"""Run all of Step 2 on made-up data."""

from __future__ import annotations

from pathlib import Path

import pytest

from home_pricing_lab.king_county import add_features, clean_sales
from home_pricing_lab.plots import plot_step2
from home_pricing_lab.step2 import BOOSTING, RIDGE, load_settings, run_step2, weekly_errors

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def results(fake_raw_sales):
    settings = load_settings(PROJECT / "config" / "value_model.yaml")
    settings["tuning"] = {
        "fold_starts": ["2014-10-01", "2014-12-01"],
        "ridge_alphas": [0.1, 10.0],
        "boosting_grid": [{"learning_rate": 0.1, "max_iter": 50, "max_leaf_nodes": 8}],
    }
    settings["intervals"]["levels"] = [0.5, 0.9]
    clean, _ = clean_sales(fake_raw_sales, 100)
    return run_step2(add_features(clean), settings)


def test_every_model_is_reported(results):
    winner = results.chosen["winner"]
    assert winner in (RIDGE, BOOSTING)
    assert list(results.accuracy["model"][-1:]) == [f"{winner}, weekly refresh"]
    assert len(results.accuracy) == 4
    assert results.accuracy.notna().all().all()


def test_the_winner_has_the_lowest_training_period_error(results):
    best = results.tuning.loc[results.tuning["cv_rmse_log"].idxmin(), "model"]
    assert results.chosen["winner"] == best


def test_intervals_are_reported_for_both_methods(results):
    assert set(results.coverage["method"]) == {"Never updated", "Weekly refresh"}
    at_90 = results.coverage[results.coverage["promised"] == 0.9]
    assert at_90["actual"].between(0.82, 0.97).all()


def test_chart_is_saved(results, tmp_path):
    path = tmp_path / "chart.png"
    plot_step2(weekly_errors(results.test_predictions, seed=0, n_draws=50), results.coverage, path)
    assert path.stat().st_size > 10_000
