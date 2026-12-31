"""Home value models and prediction intervals.

All models predict the LOG of the price. An error of 0.10 in logs is about 10%.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from home_pricing_lab.king_county import (
    ALL_FEATURES,
    LOCATION_FEATURE,
    NUMERIC_FEATURES,
    SIMPLE_FEATURES,
)


class ValueModel(Protocol):
    """Anything that predicts the log price of each sale in a table."""

    def predict(self, sales: pd.DataFrame) -> np.ndarray: ...


ModelMaker = Callable[..., Any]

# ---------------------------------------------------------------------------
# Three models, from simple to flexible. Each has fit(sales) and predict(sales).
# ---------------------------------------------------------------------------


class PricePerSqft:
    """The simple rule an agent might use: median price per square foot in the zipcode."""

    def fit(self, sales: pd.DataFrame) -> PricePerSqft:
        ratio = sales["price"] / sales["sqft_living"]
        self.overall_ = float(ratio.median())
        self.by_zipcode_ = ratio.groupby(sales[LOCATION_FEATURE]).median()
        return self

    def predict(self, sales: pd.DataFrame) -> np.ndarray:
        ratio = sales[LOCATION_FEATURE].map(self.by_zipcode_).fillna(self.overall_)
        return np.log(ratio * sales["sqft_living"]).to_numpy()


class LogPriceModel:
    """Wrap a scikit-learn pipeline so that it takes the sales table directly."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    def fit(self, sales: pd.DataFrame) -> LogPriceModel:
        self.pipeline.fit(sales[ALL_FEATURES], sales["log_price"])
        return self

    def predict(self, sales: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(sales[ALL_FEATURES])


def make_ridge(alpha: float) -> LogPriceModel:
    """Regularized regression: smooth curves in each feature plus zipcode dummies.

    alpha is the penalty. A larger alpha pulls the coefficients closer to zero.
    """
    features = ColumnTransformer(
        [
            ("curves", SplineTransformer(n_knots=5, degree=3), NUMERIC_FEATURES),
            ("simple", StandardScaler(), SIMPLE_FEATURES),
            ("zipcode", OneHotEncoder(handle_unknown="ignore"), [LOCATION_FEATURE]),
        ]
    )
    return LogPriceModel(Pipeline([("features", features), ("model", Ridge(alpha=alpha))]))


def make_boosting(
    learning_rate: float, max_iter: int, max_leaf_nodes: int, seed: int = 0
) -> LogPriceModel:
    """Gradient boosting: many small trees, each one fixing the errors of the ones before."""
    model = HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    return LogPriceModel(Pipeline([("model", model)]))


# ---------------------------------------------------------------------------
# Tuning and accuracy.
# ---------------------------------------------------------------------------


def out_of_fold_errors(
    make_model: Callable[[], Any], train: pd.DataFrame, fold_starts: Sequence[str]
) -> pd.Series:
    """Predict each month with a model that saw only earlier months. Returns actual - predicted."""
    starts = [pd.Timestamp(start) for start in fold_starts]
    ends = [*starts[1:], train["date"].max() + pd.Timedelta(days=1)]
    errors = []
    for start, end in zip(starts, ends, strict=True):
        past = train[train["date"] < start]
        month = train[(train["date"] >= start) & (train["date"] < end)]
        if past.empty or month.empty:
            raise ValueError(f"the fold that starts on {start.date()} has no data")
        errors.append(month["log_price"] - make_model().fit(past).predict(month))
    return pd.concat(errors)


def tune(
    make_model: ModelMaker,
    grid: Sequence[dict[str, Any]],
    train: pd.DataFrame,
    fold_starts: Sequence[str],
) -> tuple[dict[str, Any], pd.DataFrame, pd.Series]:
    """Try every setting. Return the best one, a table of scores, and the best one's errors."""
    rows, all_errors = [], []
    for setting in grid:
        errors = out_of_fold_errors(partial(make_model, **setting), train, fold_starts)
        rows.append({"setting": str(setting), "cv_rmse_log": root_mean_square(errors)})
        all_errors.append(errors)
    table = pd.DataFrame(rows)
    best = int(np.argmin(table["cv_rmse_log"].to_numpy()))
    return dict(grid[best]), table, all_errors[best]


def root_mean_square(errors: pd.Series | np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def percent_error(actual_log: np.ndarray, predicted_log: np.ndarray) -> np.ndarray:
    """(predicted price - actual price) / actual price."""
    return np.exp(np.asarray(predicted_log) - np.asarray(actual_log)) - 1


def accuracy(actual_log: np.ndarray, predicted_log: np.ndarray) -> dict[str, float]:
    """The usual report card for a home value model."""
    error = percent_error(actual_log, predicted_log)
    return {
        "median_abs_pct_error": float(np.median(np.abs(error))),
        "share_within_10pct": float(np.mean(np.abs(error) <= 0.10)),
        "share_within_20pct": float(np.mean(np.abs(error) <= 0.20)),
        "median_pct_error": float(np.median(error)),
        "rmse_log": root_mean_square(np.asarray(actual_log) - np.asarray(predicted_log)),
    }


def bootstrap_difference(
    actual_log: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
    seed: int,
    n_draws: int = 2000,
) -> dict[str, float]:
    """Median absolute error of A minus B, with a 95% interval. Both use the same homes."""
    a = np.abs(percent_error(actual_log, predicted_a))
    b = np.abs(percent_error(actual_log, predicted_b))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    for k in range(n_draws):
        rows = rng.integers(0, len(a), len(a))
        draws[k] = np.median(a[rows]) - np.median(b[rows])
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "difference": float(np.median(a) - np.median(b)),
        "low": float(low),
        "high": float(high),
    }


# ---------------------------------------------------------------------------
# Prediction intervals (conformal prediction).
#
# The idea: look at recent sales the model did not train on. If 90% of their errors are
# below some size, use that size for the next homes. "spread" makes the interval wider
# for homes that are hard to price and narrower for homes that are easy to price.
# ---------------------------------------------------------------------------


class SpreadModel:
    """Learn how large the error usually is for each kind of home."""

    def fit(self, sales: pd.DataFrame, errors: pd.Series, seed: int) -> SpreadModel:
        size = np.log(np.abs(errors - errors.median()) + 0.001)
        self.model_ = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=8,
            min_samples_leaf=50,
            early_stopping=False,
            random_state=seed,
        ).fit(sales.loc[errors.index, ALL_FEATURES], size)
        return self

    def predict(self, sales: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model_.predict(sales[ALL_FEATURES]))


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The error size that covers `level` of new cases, with the small-sample correction."""
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    ordered = np.sort(np.asarray(scores))
    rank = int(np.ceil((len(ordered) + 1) * level))
    if rank > len(ordered):
        raise ValueError(f"{len(ordered)} recent sales are too few for a {level:.0%} interval")
    return float(ordered[rank - 1])


def level_name(level: float) -> str:
    return f"half_width_{round(level * 100)}"


def fixed_intervals(
    recent: pd.DataFrame, new: pd.DataFrame, levels: Sequence[float]
) -> pd.DataFrame:
    """Intervals from one calibration period that is never updated.

    Both tables need the columns log_price, prediction and spread.
    """
    scores = np.abs(recent["log_price"] - recent["prediction"]) / recent["spread"]
    out = pd.DataFrame({"prediction": new["prediction"]}, index=new.index)
    for level in levels:
        out[level_name(level)] = new["spread"] * conformal_quantile(scores, level)
    return out


def known_sales(
    dates: pd.Series, refresh_date: pd.Timestamp, window_days: int, report_lag_days: int
) -> pd.Series:
    """Which sales are recent AND already reported on the refresh date."""
    last = refresh_date - pd.Timedelta(days=report_lag_days)
    first = last - pd.Timedelta(days=window_days)
    return (dates >= first) & (dates < last)


def refreshed_intervals(
    history: pd.DataFrame,
    start: str,
    levels: Sequence[float],
    window_days: int,
    report_lag_days: int,
) -> pd.DataFrame:
    """Once a week, move the price level and the interval width to match recent sales.

    The value model itself is not refit. Only past sales are used in each week.
    """
    first_day = pd.Timestamp(start)
    new = history[history["date"] >= first_day]
    week = (new["date"] - first_day).dt.days // 7
    parts = []
    for number, homes in new.groupby(week):
        refresh_date = first_day + pd.Timedelta(days=7 * int(number))
        recent = history[known_sales(history["date"], refresh_date, window_days, report_lag_days)]
        shift = float((recent["log_price"] - recent["prediction"]).median())
        parts.append(
            fixed_intervals(
                recent.assign(prediction=recent["prediction"] + shift),
                homes.assign(prediction=homes["prediction"] + shift),
                levels,
            ).assign(level_shift=shift, refresh_date=refresh_date)
        )
    return pd.concat(parts).loc[new.index]


def is_covered(actual_log: pd.Series, intervals: pd.DataFrame, level: float) -> pd.Series:
    """True when the actual price is inside the interval."""
    return (actual_log - intervals["prediction"]).abs() <= intervals[level_name(level)]


def coverage_table(
    actual_log: pd.Series, intervals: pd.DataFrame, levels: Sequence[float]
) -> pd.DataFrame:
    """Promised coverage next to actual coverage, and how wide the intervals are."""
    rows = []
    for level in levels:
        covered = is_covered(actual_log, intervals, level)
        half = intervals[level_name(level)]
        rows.append(
            {
                "promised": level,
                "actual": float(covered.mean()),
                "standard_error": float(
                    np.sqrt(covered.mean() * (1 - covered.mean()) / len(covered))
                ),
                "median_width_pct": float(np.median(np.exp(half) - np.exp(-half))),
            }
        )
    return pd.DataFrame(rows)
