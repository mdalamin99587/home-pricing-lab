"""Statistics for the pricing A/B test: sample size, CUPED and group effects.

Nothing here knows about homes. The functions work for any two-group test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, chisquare, norm


@dataclass(frozen=True)
class Effect:
    """Average effect of the treatment, with a 95% interval."""

    effect: float
    standard_error: float

    @property
    def low(self) -> float:
        return self.effect - 1.96 * self.standard_error

    @property
    def high(self) -> float:
        return self.effect + 1.96 * self.standard_error

    @property
    def p_value(self) -> float:
        return float(2 * norm.sf(abs(self.effect / self.standard_error)))


def homes_needed(
    sd: float,
    smallest_effect: float,
    significance: float,
    power: float,
    treated_share: float = 0.5,
    r_squared: float = 0.0,
) -> int:
    """Total number of homes for a two-sided test.

    r_squared is the share of the variance that CUPED removes.
    Stata: power twomeans 0 2500, sd(38000)
    """
    if sd <= 0 or smallest_effect == 0:
        raise ValueError("sd must be positive and smallest_effect cannot be zero")
    if not (0 < significance < 1 and 0 < power < 1 and 0 < treated_share < 1):
        raise ValueError("significance, power and treated_share must be between 0 and 1")
    if not 0 <= r_squared < 1:
        raise ValueError("r_squared must be between 0 and 1")
    z = norm.isf(significance / 2) + norm.ppf(power)
    variance = sd**2 * (1 - r_squared)
    total = variance * (z / smallest_effect) ** 2 / (treated_share * (1 - treated_share))
    return int(np.ceil(total))


def assign(n: int, treated_share: float, rng: np.random.Generator) -> np.ndarray:
    """Treat exactly the planned share of homes, chosen at random."""
    treated = np.zeros(n, dtype=bool)
    treated[rng.permutation(n)[: round(n * treated_share)]] = True
    return treated


def sample_ratio_p_value(treated: np.ndarray, treated_share: float) -> float:
    """A very small value means that the assignment itself is broken."""
    n, n_treated = len(treated), int(treated.sum())
    expected = [n * treated_share, n * (1 - treated_share)]
    return float(chisquare([n_treated, n - n_treated], expected).pvalue)


def difference_in_means(outcome: np.ndarray, treated: np.ndarray) -> Effect:
    """Stata: regress outcome treated, vce(robust)"""
    a, b = outcome[treated], outcome[~treated]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("both groups need at least 2 homes")
    error = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return Effect(float(a.mean() - b.mean()), float(error))


def cuped(outcome: np.ndarray, covariate: np.ndarray, treated: np.ndarray) -> np.ndarray:
    """Remove the part of the outcome that was predictable before the test started.

    The covariate must be fixed before assignment. Then it cannot carry any effect of the
    treatment, and removing it changes the noise but not the answer.
    """
    theta_top = theta_bottom = 0.0
    for group in (treated, ~treated):  # slopes within groups, so the effect does not leak in
        x = covariate[group] - covariate[group].mean()
        theta_top += float(np.sum(x * outcome[group]))
        theta_bottom += float(np.sum(x**2))
    if theta_bottom == 0:
        raise ValueError("the covariate does not vary")
    return outcome - theta_top / theta_bottom * (covariate - covariate.mean())


def effect_by_group(outcome: np.ndarray, treated: np.ndarray, group: pd.Series) -> pd.DataFrame:
    """The effect inside each group."""
    rows = []
    for name in group.cat.categories:
        inside = (group == name).to_numpy()
        effect = difference_in_means(outcome[inside], treated[inside])
        rows.append(
            {
                "group": name,
                "homes": int(inside.sum()),
                "effect": effect.effect,
                "standard_error": effect.standard_error,
                "low": effect.low,
                "high": effect.high,
            }
        )
    return pd.DataFrame(rows)


def equal_effects_p_value(table: pd.DataFrame) -> float:
    """Test that all groups have the same effect. This is the test to trust for heterogeneity.

    One group can look significant and another not, even when their effects are the same.
    """
    weight = 1 / table["standard_error"] ** 2
    average = np.sum(weight * table["effect"]) / weight.sum()
    statistic = float(np.sum(weight * (table["effect"] - average) ** 2))
    return float(chi2.sf(statistic, len(table) - 1))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Adjust p-values because we ask more than one question (Holm's method)."""
    adjusted: dict[str, float] = {}
    running = 0.0
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, p * (len(ordered) - rank)))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}
