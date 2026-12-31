"""Charts for the README and the docs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

BLUE, ORANGE, GRAY, BLACK = "#257de0", "#c4500f", "#6b6b6b", "#191919"

# One color and one marker per method, the same in every panel.
STYLE: dict[str, dict[str, Any]] = {
    "Never updated": {"color": ORANGE, "marker": "s", "linestyle": "--"},
    "Weekly refresh": {"color": BLUE, "marker": "o", "linestyle": "-"},
}
SETTINGS: dict[Any, Any] = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
}


@contextmanager
def two_panels(path: str | Path, height: float = 3.3) -> Iterator[tuple[Figure, Axes, Axes]]:
    """Open a figure with two panels, and save it at the end."""
    with plt.rc_context(SETTINGS):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, height), layout="constrained")
        yield fig, left, right
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    plt.close(fig)


MIN_HOMES_PER_WEEK = 30  # a median of one or two sales says nothing


def plot_step2(weekly: pd.DataFrame, coverage: pd.DataFrame, path: str | Path) -> plt.Figure:
    """Left: error by week. Right: promised against actual coverage."""
    weekly = weekly[weekly["homes"] >= MIN_HOMES_PER_WEEK]
    with two_panels(path) as (fig, left, right):
        for method, style in STYLE.items():
            rows = weekly[weekly["method"] == method]
            offset = pd.Timedelta(days=-0.6 if method == "Never updated" else 0.6)
            middle = 100 * rows["median_pct_error"]
            bars = [middle - 100 * rows["low"], 100 * rows["high"] - middle]
            left.errorbar(rows["week_of"] + offset, middle, yerr=bars, ms=4, lw=1.4, **style)
        left.axhline(0, color="#6b6b6b", lw=0.8, zorder=0)
        left.set_title("Predicted prices fall behind a rising market")
        left.set_ylabel("Median error, predicted minus actual (%)")
        left.set_xlabel("Week that starts on (2015)")
        left.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.WE, interval=2))
        left.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        left.margins(y=0.08)

        ends = [45, 100]
        right.plot(ends, ends, color="#6b6b6b", lw=0.8, zorder=0)
        for method, style in STYLE.items():
            rows = coverage[coverage["method"] == method]
            right.errorbar(
                100 * rows["promised"],
                100 * rows["actual"],
                yerr=196 * rows["standard_error"],
                ms=4,
                lw=1.4,
                label=method,
                **style,
            )
        right.text(64, 68, "actual = promised", color="#6b6b6b", fontsize=8, ha="right")
        right.set_title("The refresh keeps the promised coverage")
        right.set_xlabel("Promised coverage (%)")
        right.set_ylabel("Homes sold inside the interval (%)")
        right.set_xticks([50, 80, 90, 95])
        right.set_yticks([50, 60, 70, 80, 90, 100])
        fig.legend(
            *right.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
        )
    return fig


def _dots(ax: Axes, table: pd.DataFrame, value: str, color: str, y: np.ndarray, **kw: Any) -> None:
    """Horizontal dots with 95% intervals. The table needs the columns low and high."""
    bars = np.array([table[value] - table["low"], table["high"] - table[value]])
    ax.errorbar(table[value], y, xerr=bars, fmt="o", ms=4, lw=1.4, color=color, **kw)


METHOD_NAMES = {
    "naive": "Naive Poisson",
    "controls": "With controls",
    "double_ml": "Double ML",
    "double_ml_iv": "Double ML + IV",
    "structural": "Structural model",
}


def plot_step3(
    estimates: pd.DataFrame, curves: pd.DataFrame, truth: float, path: str | Path
) -> Figure:
    """Left: the five estimates and the truth. Right: demand curves."""
    with two_panels(path) as (fig, left, right):
        y = np.arange(len(estimates))[::-1]
        solved = estimates["method"].isin(["double_ml_iv", "structural"]).to_numpy()
        _dots(left, estimates[~solved], "elasticity", ORANGE, y[~solved])
        _dots(left, estimates[solved], "elasticity", BLUE, y[solved])
        left.axvline(truth, color=BLACK, lw=0.9, ls=":", zorder=0)
        left.text(truth + 0.25, len(estimates) - 0.45, f"true value ({truth:g})", fontsize=8)
        left.set_yticks(y, [METHOD_NAMES[m] for m in estimates["method"]])
        left.set_ylim(-0.6, len(estimates) - 0.1)
        left.set_xlabel("Estimated price elasticity")
        left.set_title("Only the last two find the true elasticity")

        lines = {
            "truth": ("True curve", BLACK, ":"),
            "naive": ("Naive with controls", ORANGE, "--"),
            "structural": ("Structural model", BLUE, "-"),
        }
        for column, (label, color, dash) in lines.items():
            right.plot(
                100 * (curves["price_to_predicted"] - 1),
                100 * curves[column],
                color=color,
                ls=dash,
                lw=1.8 if column == "truth" else 1.4,
                label=label,
                zorder=3 if column == "truth" else 2,
            )
        right.set_xlabel("List price relative to predicted value (%)")
        right.set_ylabel("Sold within 4 weeks (%)")
        right.set_ylim(0)
        right.set_title("The naive demand curve is too flat")
        right.legend(frameon=False, loc="upper right")
    return fig


def plot_step4(plans: pd.DataFrame, policies: pd.DataFrame, path: str | Path) -> Figure:
    """Left: recommended prices by week. Right: gain of each policy over the analysts."""
    with two_panels(path) as (fig, left, right):
        looks = [(BLUE, "-"), (ORANGE, "--")]
        for (name, plan), (color, dash) in zip(plans.groupby("home", sort=False), looks):
            left.plot(
                plan["week"],
                100 * (plan["price_to_predicted"] - 1),
                color=color,
                ls=dash,
                lw=1.6,
                label=name,
            )
        left.axhline(0, color=GRAY, lw=0.8, zorder=0)
        left.set_xlabel("Week on the market")
        left.set_ylabel("List price relative to predicted value (%)")
        left.set_title("Start above value, then cut every week")
        left.legend(frameon=False, loc="lower left")

        short = {
            "Optimizer, naive elasticity": "Naive elasticity",
            "Optimizer, structural model": "Structural model",
            "Optimizer, structural model and analyst price, no cuts": "+ analyst price, no cuts",
            "Optimizer, structural model and analyst price": "+ analyst price, weekly cuts",
            "Optimizer that knows the true parameters": "True parameters known",
        }
        rows = policies[policies["policy"].isin(short)].copy()
        rows["gain"] = rows["gain_over_analysts"] / 1000
        rows["low"] = rows["gain"] - 1.96 * rows["gain_standard_error"] / 1000
        rows["high"] = rows["gain"] + 1.96 * rows["gain_standard_error"] / 1000
        y = np.arange(len(rows))[::-1]
        right.axvline(0, color=GRAY, lw=0.8, zorder=0)
        _dots(right, rows, "gain", BLUE, y)
        right.set_yticks(y, [short[name] for name in rows["policy"]])
        right.set_ylim(-0.6, len(rows) - 0.4)
        right.set_xlabel("Gain per home ($1,000)")
        right.set_title("A biased elasticity loses money")
    return fig


def plot_step5(
    estimates: pd.DataFrame, groups: pd.DataFrame, true_effect: float, path: str | Path
) -> Figure:
    """Left: average effect with and without CUPED. Right: effect by group."""
    thousand = 1000.0
    with two_panels(path) as (fig, left, right):
        rows = estimates.assign(
            **{name: estimates[name] / thousand for name in ("effect", "low", "high")}
        )
        y = np.arange(len(rows))[::-1]
        _dots(left, rows, "effect", BLUE, y, label="Estimate from the test")
        left.scatter(
            [true_effect / thousand] * len(rows),
            y - 0.18,
            marker="D",
            s=18,
            color=BLACK,
            label="True effect",
        )
        left.set_yticks(y, rows["method"])
        left.set_ylim(-0.7, len(rows) - 0.3)
        left.set_xlim(0)
        left.set_xlabel("Gain in profit per home ($1,000)")
        left.set_title("CUPED gives a narrower interval")

        rows = groups.assign(
            **{name: groups[name] / thousand for name in ("effect", "low", "high", "true_effect")}
        )
        style = (rows["question"] == "Analyst's usual pricing").to_numpy()
        height = np.arange(len(rows))[::-1] + np.where(style, 0.7, 0.0)
        _dots(right, rows, "effect", BLUE, height)
        right.scatter(rows["true_effect"], height - 0.22, marker="D", s=18, color=BLACK)
        names = [
            f"{g}-pricing analysts" if is_style else f"{g} zone"
            for g, is_style in zip(rows["group"], style, strict=True)
        ]
        right.set_yticks(height, names)
        right.set_xlim(0)
        right.set_xlabel("Gain in profit per home ($1,000)")
        right.set_title("Largest where analysts price low")
        fig.legend(
            *left.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
        )
    return fig
