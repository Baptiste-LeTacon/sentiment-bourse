"""Measures of prediction and their uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

LAGS = 5
MIN_NAMES = 20


@dataclass(frozen=True)
class Estimate:
    value: float
    error: float
    observations: int

    @property
    def t(self) -> float:
        return self.value / self.error

    @property
    def p(self) -> float:
        """Two-sided p-value, normal approximation."""
        return float(2 * norm.sf(abs(self.t)))

    def as_dict(self) -> dict[str, float]:
        return {
            "value": self.value,
            "low": self.value - 1.96 * self.error,
            "high": self.value + 1.96 * self.error,
            "t": self.t,
            "p": self.p,
            "n": self.observations,
        }


def slope(x: pd.Series, y: pd.Series, lags: int = LAGS) -> Estimate:
    """OLS slope of y on x (with intercept) and its Newey-West standard error."""
    both = pd.concat([x, y], axis=1).dropna().to_numpy(float)
    centred = both[:, 0] - both[:, 0].mean()
    target = both[:, 1] - both[:, 1].mean()
    power = centred @ centred
    beta = centred @ target / power
    score = centred * (target - beta * centred)
    return Estimate(float(beta), float(np.sqrt(_long_run(score, lags)) / power), len(both))


def mean(values: pd.Series, lags: int = LAGS) -> Estimate:
    """Mean of a daily series and its Newey-West standard error."""
    x = values.dropna().to_numpy(float)
    average = x.mean()
    return Estimate(float(average), float(np.sqrt(_long_run(x - average, lags)) / len(x)), len(x))


def _long_run(score: np.ndarray, lags: int) -> float:
    """Sum of squares plus Bartlett-weighted autocovariances (Newey and West, 1987)."""
    total = score @ score
    for lag in range(1, lags + 1):
        total += 2 * (1 - lag / (lags + 1)) * (score[lag:] @ score[:-lag])
    return float(total)


def rank_ic(signal: pd.DataFrame, outcome: pd.DataFrame, min_names: int = MIN_NAMES) -> pd.Series:
    """Spearman correlation between signal and outcome across stocks, day by day."""
    signal, outcome = signal.align(outcome, join="inner")
    valid = signal.notna() & outcome.notna()
    a = signal.where(valid).rank(axis=1)
    b = outcome.where(valid).rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    scale = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1)).replace(0, np.nan)
    return ((a * b).sum(axis=1) / scale).where(valid.sum(axis=1) >= min_names)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values: control the risk of even one false discovery."""
    adjusted, running = {}, 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def placebo(measure, signal, draws: int = 1000, gap: int = 20, seed: int = 0) -> dict[str, float]:
    """How often a signal moved to the wrong dates does as well as the real one.

    Shifting the whole signal in a circle keeps its memory and its cross-section and
    only breaks the link with the returns. `measure` maps a signal to a number.
    """
    actual = measure(signal)
    shifts = np.random.default_rng(seed).integers(gap, len(signal) - gap, draws)
    fake = np.array(
        [
            measure(signal.iloc[np.roll(np.arange(len(signal)), s)].set_axis(signal.index))
            for s in shifts
        ]
    )
    exceed = int((np.abs(fake) >= abs(actual)).sum())
    return {"actual": float(actual), "p": (1 + exceed) / (draws + 1), "sd": float(fake.std())}


def long_short(
    signal: pd.DataFrame,
    outcome: pd.DataFrame,
    cost_bps: float,
    share: float = 0.2,
    min_names: int = MIN_NAMES,
) -> pd.Series:
    """Daily return of buying the most positive fifth and selling the most negative.

    Both sides are opened at the open and closed at the close, so each day pays the
    cost four times: in and out, for the long side and for the short side.
    """
    # Trading picks stocks on the signal alone; a missing return is not known in advance
    names = signal.notna().sum(axis=1)
    rank = signal.rank(axis=1, method="first")
    size = np.floor(names * share).where(names >= min_names)
    long = rank.gt(names - size, axis=0)
    short = rank.le(size, axis=0)
    spread = outcome.where(long).mean(axis=1) - outcome.where(short).mean(axis=1)
    return (spread - 4 * cost_bps / 1e4).where(size.notna())


def sharpe(daily: pd.Series) -> float:
    return float(np.sqrt(252) * daily.mean() / daily.std())
