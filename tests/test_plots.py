"""The charts for Steps 3 to 5 can be drawn from the saved results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from home_pricing_lab.plots import plot_step3, plot_step4, plot_step5

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_step3_chart(tmp_path):
    estimates = pd.read_csv(RESULTS / "step3" / "estimates.csv")
    curves = pd.read_csv(RESULTS / "step3" / "demand_curves.csv")
    figure = plot_step3(estimates, curves, -15.0, tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 10_000
    assert len(figure.axes[0].get_yticks()) == len(estimates)


def test_step4_chart(tmp_path):
    plans = pd.read_csv(RESULTS / "step4" / "example_plans.csv")
    policies = pd.read_csv(RESULTS / "step4" / "policies.csv")
    figure = plot_step4(plans, policies, tmp_path / "b.png")
    assert (tmp_path / "b.png").stat().st_size > 10_000
    assert len(figure.axes[1].get_yticks()) == len(policies) - 1  # all but the analysts


def test_step5_chart(tmp_path):
    folder = RESULTS / "step5"
    truth = json.loads((folder / "summary.json").read_text("utf-8"))["true_effect"]
    groups = pd.read_csv(folder / "groups.csv")
    figure = plot_step5(pd.read_csv(folder / "estimates.csv"), groups, truth, tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 10_000
    assert len(figure.axes[1].get_yticks()) == len(groups)
