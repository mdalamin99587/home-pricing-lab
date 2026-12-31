"""Tests for the value models and the prediction intervals. All data here are made up."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from home_pricing_lab.king_county import add_features, split_by_date
from home_pricing_lab.value_model import (
    PricePerSqft,
    SpreadModel,
    accuracy,
    bootstrap_difference,
    conformal_quantile,
    coverage_table,
    fixed_intervals,
    known_sales,
    make_boosting,
    make_ridge,
    out_of_fold_errors,
    refreshed_intervals,
    tune,
)

SMALL_BOOSTING = {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 8}


@pytest.fixture(scope="module")
def sales(fake_raw_sales):
    return add_features(fake_raw_sales.sort_values("date", ignore_index=True))


@pytest.fixture(scope="module")
def periods(sales):
    return split_by_date(sales, "2015-02-01", "2015-04-01")


# --- The models ---------------------------------------------------------------


def test_price_per_sqft_by_hand():
    train = pd.DataFrame(
        {"price": [100.0, 300.0, 1000.0], "sqft_living": [1, 1, 2], "zipcode": [1, 1, 2]}
    )
    new = pd.DataFrame({"sqft_living": [10, 10, 10], "zipcode": [1, 2, 99]})
    # Zipcode 1: 200 per sqft. Zipcode 2: 500. Unknown zipcode: overall median, 300.
    prices = np.exp(PricePerSqft().fit(train).predict(new))
    np.testing.assert_allclose(prices, [2000, 5000, 3000])


@pytest.mark.parametrize(
    "model", [make_ridge(1.0), make_boosting(**SMALL_BOOSTING)], ids=["ridge", "boosting"]
)
def test_models_get_close_to_the_known_noise(model, periods):
    """The made-up prices have noise of 0.10 in logs. No model can beat that by much."""
    train, _, test = periods
    error = accuracy(test["log_price"], model.fit(train).predict(test))["rmse_log"]
    baseline = accuracy(test["log_price"], PricePerSqft().fit(train).predict(test))["rmse_log"]
    assert 0.09 < error < 0.13
    assert error < baseline


def test_larger_penalty_gives_smaller_coefficients(periods):
    size = [
        np.square(make_ridge(alpha).fit(periods[0]).pipeline["model"].coef_).sum()
        for alpha in (0.1, 100.0)
    ]
    assert size[1] < size[0]


# --- Tuning -------------------------------------------------------------------


def test_folds_never_see_the_future(periods):
    train = periods[0]
    seen = []

    class Spy:
        def fit(self, past):
            self.last_day = past["date"].max()
            return self

        def predict(self, month):
            seen.append((self.last_day, month["date"].min()))
            return np.zeros(len(month))

    errors = out_of_fold_errors(Spy, train, ["2014-10-01", "2014-12-01"])
    assert len(seen) == 2
    assert all(last < first for last, first in seen)
    assert (train.loc[errors.index, "date"] >= "2014-10-01").all()


def test_tune_picks_the_lowest_error(periods):
    grid = [{"alpha": 1e6}, {"alpha": 1.0}]
    best, table, errors = tune(make_ridge, grid, periods[0], ["2014-10-01", "2014-12-01"])
    assert best == {"alpha": 1.0}
    assert table["cv_rmse_log"][1] < table["cv_rmse_log"][0]
    assert np.sqrt(np.mean(errors**2)) == pytest.approx(table["cv_rmse_log"][1])


# --- Accuracy -----------------------------------------------------------------


def test_accuracy_by_hand():
    actual = np.log([100.0, 100.0, 100.0])
    predicted = np.log([105.0, 85.0, 130.0])  # errors: +5%, -15%, +30%
    report = accuracy(actual, predicted)
    assert report["median_abs_pct_error"] == pytest.approx(0.15)
    assert report["share_within_10pct"] == pytest.approx(1 / 3)
    assert report["share_within_20pct"] == pytest.approx(2 / 3)
    assert report["median_pct_error"] == pytest.approx(0.05)


def test_bootstrap_difference_finds_the_better_model():
    rng = np.random.default_rng(0)
    actual = rng.normal(13, 0.5, 2000)
    good, bad = actual + rng.normal(0, 0.05, 2000), actual + rng.normal(0, 0.20, 2000)
    result = bootstrap_difference(actual, good, bad, seed=0, n_draws=200)
    assert result["low"] <= result["difference"] <= result["high"] < 0


# --- Prediction intervals -----------------------------------------------------


def test_conformal_quantile_by_hand():
    # 9 errors and a 90% level: rank = ceil(10 * 0.9) = 9, so the largest error.
    assert conformal_quantile(np.arange(1, 10), 0.9) == 9
    assert conformal_quantile(np.arange(1, 10), 0.5) == 5


def test_conformal_quantile_rejects_impossible_requests():
    with pytest.raises(ValueError, match="too few"):
        conformal_quantile(np.arange(5), 0.95)
    with pytest.raises(ValueError, match="between"):
        conformal_quantile(np.arange(5), 1.5)


def make_history(drift_per_day: float = 0.0, n_per_day: int = 40) -> pd.DataFrame:
    """Made-up predictions with errors that may drift upward over time."""
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(120), n_per_day)
    spread = rng.uniform(0.05, 0.20, len(days))
    prediction = rng.normal(13, 0.5, len(days))
    return pd.DataFrame(
        {
            "date": pd.Timestamp("2015-01-01") + pd.to_timedelta(days, unit="D"),
            "prediction": prediction,
            "spread": spread,
            "log_price": prediction + drift_per_day * days + rng.normal(0, 1, len(days)) * spread,
        }
    )


START, LEVELS = "2015-03-01", [0.5, 0.9]


def test_intervals_keep_their_promise_when_nothing_changes():
    history = make_history()
    old, new = history[history["date"] < START], history[history["date"] >= START]
    table = coverage_table(new["log_price"], fixed_intervals(old, new, LEVELS), LEVELS)
    assert (abs(table["actual"] - table["promised"]) < 0.04).all()


def test_refresh_repairs_a_drifting_market():
    history = make_history(drift_per_day=0.003)
    old, new = history[history["date"] < START], history[history["date"] >= START]
    fixed = coverage_table(new["log_price"], fixed_intervals(old, new, LEVELS), LEVELS)
    refreshed = refreshed_intervals(history, START, LEVELS, window_days=14, report_lag_days=0)
    repaired = coverage_table(new["log_price"], refreshed, LEVELS)
    assert fixed["actual"][1] < 0.80
    assert repaired["actual"][1] > 0.86


def test_known_sales_respects_the_window_and_the_delay():
    dates = pd.Series(pd.date_range("2015-02-01", "2015-04-10"))
    known = dates[known_sales(dates, pd.Timestamp("2015-04-01"), 28, 7)]
    assert known.min() == pd.Timestamp("2015-02-25")
    assert known.max() == pd.Timestamp("2015-03-24")


def test_refresh_never_uses_future_sales():
    """Change every price from March 15 on. Intervals for earlier weeks must not move."""
    history = make_history()
    changed = history.copy()
    late = changed["date"] >= "2015-03-15"
    changed.loc[late, "log_price"] += 5
    a = refreshed_intervals(history, START, LEVELS, 28, 7)
    b = refreshed_intervals(changed, START, LEVELS, 28, 7)
    # The refresh on March 22 still knows sales up to March 14 only.
    early = a["refresh_date"] <= "2015-03-22"
    pd.testing.assert_frame_equal(a[early], b[early])
    assert not a[~early].equals(b[~early])


def test_spread_model_is_wider_for_harder_homes(sales):
    rng = np.random.default_rng(5)
    noise = np.where(sales["zipcode"] == 98004, 0.40, 0.05)
    errors = pd.Series(rng.normal(0, 1, len(sales)) * noise, index=sales.index)
    spread = SpreadModel().fit(sales, errors, seed=0).predict(sales)
    hard = sales["zipcode"] == 98004
    assert np.median(spread[hard]) > 3 * np.median(spread[~hard])
    assert (spread > 0).all()
