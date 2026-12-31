"""The README and the docs may only show numbers that are in the saved results."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from home_pricing_lab.config import load_config
from home_pricing_lab.simulate import simulate_market

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

# Another computer can give a result that differs in the last digits. The optimizer then
# picks a price that differs by less than a cent, and other random buyers show up.
TOLERANCE = 0.005


def text(name: str) -> str:
    return (PROJECT / name).read_text("utf-8")


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def table_rows(page: str, header: str) -> list[list[float]]:
    """The numbers in each row of the Markdown table that starts with this header."""
    lines = text(page).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = "|".join(line.split("|")[2:])  # skip the name of the row
        found = re.findall(r"-?\$?\d[\d,]*\.?\d*", cells)
        rows.append([float(number.replace("$", "").replace(",", "")) for number in found])
    return rows


def test_step1_table():
    config = load_config(PROJECT / "config" / "simulation.yaml")
    market = simulate_market(config)
    first = market.weekly[market.weekly["week_on_market"] == 1].reset_index(drop=True)
    shares = [
        first["sold"].groupby(pd.qcut(first["list_price"] / value, 5), observed=True).mean()
        for value in (market.listings["predicted_value"], market.truth_homes["true_value"])
    ]
    for left, right in zip(*shares, strict=True):
        assert f"| {left:.1%} | {right:.1%} |" in text("docs/step1.md")


def test_step2_tables():
    page = text("docs/step2.md")
    for row in table("step2/accuracy.csv").itertuples():
        line = (
            f"| {row.model} | {row.median_abs_pct_error:.1%} | {row.share_within_10pct:.1%} "
            f"| {row.median_pct_error:.1%} |"
        )
        assert line in page
        assert f"{row.median_abs_pct_error:.1%}" in text("README.md")
    coverage = table("step2/coverage.csv").pivot(
        index="promised", columns="method", values="actual"
    )
    for level, row in coverage.iterrows():
        line = f"| {level:.0%} | {row['Never updated']:.1%} | {row['Weekly refresh']:.1%} |"
        assert line in page


@pytest.mark.parametrize("page", ["README.md", "docs/step3.md"])
def test_step3_estimates(page):
    rows = table_rows(page, "| Estimator | Elasticity | 95% interval |")
    expected = table("step3/estimates.csv")[["elasticity", "low", "high"]]
    np.testing.assert_allclose(rows, expected, atol=0.051)


def test_step3_repeats():
    rows = table_rows("docs/step3.md", "| Estimator | Average estimate |")
    repeats = table("step3/repeats.csv")
    main = repeats[repeats["case"] == "Main case"]
    expected = main[["average_estimate", "spread", "coverage_95"]] * [1, 1, 100]
    np.testing.assert_allclose(rows, expected, atol=0.051)


@pytest.mark.parametrize("page", ["README.md", "docs/step4.md"])
def test_step4_policies(page):
    rows = table_rows(page, "| Policy | Profit per home | Gain over analysts |")
    expected = table("step4/policies.csv")[["profit_per_home", "gain_over_analysts"]]
    assert len(rows) == len(expected)
    assert rows[0][0] == pytest.approx(expected.iloc[0, 0], rel=TOLERANCE)  # the analysts
    np.testing.assert_allclose([row[:2] for row in rows[1:]], expected[1:], rtol=TOLERANCE)


def test_step4_sensitivity():
    rows = table_rows("docs/step4.md", "| Case | List price | Price in week 9 |")
    columns = ["list_price", "price_week_9", "expected_weeks", "expected_profit"]
    expected = table("step4/sensitivity.csv")[columns]
    np.testing.assert_allclose([row[:4] for row in rows], expected, rtol=TOLERANCE, atol=0.051)


def test_step5_numbers():
    rows = table_rows("docs/step5.md", "| Method | Effect per home | 95% interval |")
    expected = table("step5/estimates.csv")[["effect", "low", "high"]]
    np.testing.assert_allclose(rows, expected, rtol=TOLERANCE)

    rows = table_rows("docs/step5.md", "| Group | Homes | Effect with CUPED |")
    expected = table("step5/groups.csv")[["homes", "effect", "low", "high", "true_effect"]]
    np.testing.assert_allclose(rows, expected, rtol=TOLERANCE, atol=1)

    summary = json.loads((RESULTS / "step5" / "summary.json").read_text("utf-8"))
    for name in ("homes_with_cuped", "homes_without_cuped"):
        assert f"{summary['plan'][name]:,}" in text("docs/step5.md")
        assert f"{summary['plan'][name]:,}" in text("README.md")
    shown = re.search(r"The true gain is \$([\d,]+)", text("README.md"))
    assert shown is not None
    true_gain = float(shown.group(1).replace(",", ""))
    assert true_gain == pytest.approx(summary["true_effect"], rel=TOLERANCE)


def test_a_wrong_number_would_be_caught():
    """The tolerance is small enough to notice a typing mistake."""
    rows = table_rows("docs/step4.md", "| Policy | Profit per home | Gain over analysts |")
    profit = table("step4/policies.csv")["profit_per_home"].iloc[-1]
    assert rows[-1][0] == pytest.approx(profit, rel=TOLERANCE)
    assert rows[-1][0] + 100 != pytest.approx(profit, rel=TOLERANCE)


def test_links_and_pictures_exist():
    for page in [PROJECT / "README.md", *(PROJECT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\((?!http)([^)#]+)\)", page.read_text("utf-8")):
            assert (page.parent / target).exists(), f"{page.name} points to {target}"


def test_simulated_results_are_labeled():
    for step in (1, 3, 4, 5):
        assert "**All data in this step are simulated.**" in text(f"docs/step{step}.md")
    assert "**All data in this step are real.**" in text("docs/step2.md")
    for name in ("step3", "step5"):
        assert "SIMULATED" in (RESULTS / name / "summary.json").read_text("utf-8")
    assert "SIMULATED" in text("models/demand_model.json")
