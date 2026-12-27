"""Risk of a session, attention of the news, and forecasts that only use the past."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats

FLOOR = 1e-8  # variance of a session that did not move
WEEKS, MIN_WEEKS = 12, 6
LIMIT = 1.0
MIN_ARTICLES, ARTICLE_DAYS = 3, 84


def session_variance(bars: pd.DataFrame) -> pd.Series:
    """Garman and Klass (1980): variance from open to close, using the high and the low."""
    wide = np.log(bars["high"] / bars["low"]) ** 2 / 2
    drift = (2 * np.log(2) - 1) * np.log(bars["close"] / bars["open"]) ** 2
    return (wide - drift).clip(lower=FLOOR)


def night_jump(bars: pd.DataFrame) -> pd.Series:
    """Log return from the previous close to the open, dividends and splits included."""
    factor = bars["adjusted"] / bars["close"]
    return np.log(bars["open"] * factor / bars["adjusted"].shift(1))


def past_risk(bars: pd.DataFrame) -> pd.DataFrame:
    """HAR features for session t, known at the close of t - 1 (Corsi, 2009)."""
    total = session_variance(bars) + night_jump(bars) ** 2
    features = {
        name: np.log(total.rolling(n).mean()) for name, n in (("d", 1), ("w", 5), ("m", 21))
    }
    return pd.DataFrame(features).shift(1)


def past_falls(bars: pd.DataFrame) -> pd.DataFrame:
    """Falls of the last 1, 5 and 21 sessions, 0 if the price rose (Corsi and Reno, 2012).

    Risk rises more after a fall than after a rise of the same size.
    """
    price = np.log(bars["adjusted"])
    falls = {f"fall_{n}": price.diff(n).clip(upper=0) for n in (1, 5, 21)}
    return pd.DataFrame(falls).shift(1)


def after_break(sessions: pd.DatetimeIndex) -> pd.Series:
    """1 for a session that follows a weekend or a holiday."""
    gap = pd.Series(sessions, index=sessions).diff().dt.days
    return (gap > 1).astype(float)


def attention(logs: pd.DataFrame) -> pd.DataFrame:
    """Log number of articles minus its recent mean for the same weekday, limited to +-1.

    `logs` has one row per calendar day; days without a GDELT file are NaN.
    """
    if (logs.index.to_series().diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError("one row per calendar day is needed")
    usual = logs.groupby(logs.index.day_of_week).transform(
        lambda x: x.shift(1).rolling(WEEKS, min_periods=MIN_WEEKS).mean()
    )
    return (logs - usual).clip(-LIMIT, LIMIT)


def company_attention(articles: pd.DataFrame) -> pd.DataFrame:
    """Attention of companies that the press usually follows; 0 articles is a real value."""
    usual = articles.shift(1).rolling(ARTICLE_DAYS, min_periods=ARTICLE_DAYS // 2).mean()
    return attention(np.log1p(articles)).where(usual >= MIN_ARTICLES)


def to_sessions(daily: pd.DataFrame, session: pd.Series, sessions: pd.DatetimeIndex):
    """Mean over the news days that serve each session."""
    return daily.groupby(session.to_numpy()).mean().reindex(sessions)


def partial(y: pd.Series, signal: pd.Series, controls: pd.DataFrame, lags: int) -> stats.Estimate:
    """Coefficient of `signal` in a regression of y on signal and controls.

    Removing the controls from both sides first gives the same coefficient and the same
    Newey-West error as the full regression (Frisch, Waugh and Lovell).
    """
    table = pd.concat([y.rename("_y"), signal.rename("_x"), controls], axis=1).dropna()
    x = np.column_stack([np.ones(len(table)), table.iloc[:, 2:]])
    basis, _ = np.linalg.qr(x)
    pair = table[["_y", "_x"]].to_numpy()
    rest = pd.DataFrame(pair - basis @ (basis.T @ pair), index=table.index)
    return stats.slope(rest[1], rest[0], lags)


def expanding_forecast(y: pd.Series, features: pd.DataFrame, start: str) -> pd.Series:
    """Variance of each session from `start`, by a log regression on earlier sessions only.

    The mean exponential of the residuals (Duan, 1983) turns the forecast of a logarithm
    into the forecast of a variance.
    """
    table = pd.concat([y.rename("_y"), features], axis=1).dropna()
    x = np.column_stack([np.ones(len(table)), table.iloc[:, 1:]])
    target = table["_y"].to_numpy()
    first = table.index.searchsorted(pd.Timestamp(start))
    result = {}
    for t in range(first, len(table)):
        beta, *_ = np.linalg.lstsq(x[:t], target[:t], rcond=None)
        smear = np.exp(target[:t] - x[:t] @ beta).mean()
        result[table.index[t]] = np.exp(x[t] @ beta) * smear
    return pd.Series(result, dtype=float)


def qlike(realised: pd.Series, forecast: pd.Series) -> pd.Series:
    """Loss that is zero for a perfect forecast and punishes underestimated risk most."""
    ratio = realised / forecast
    return ratio - np.log(ratio) - 1


def surprise(y: pd.DataFrame, features: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Log risk of companies minus a common forecast, refitted each year on earlier years.

    `y` and each feature are tables session x company.
    """
    stacked = pd.DataFrame({k: v.stack() for k, v in ({"_y": y} | features).items()}).dropna()
    year = stacked.index.get_level_values(0).year
    x = np.column_stack([np.ones(len(stacked)), stacked.iloc[:, 1:]])
    target = stacked["_y"].to_numpy()
    rest = np.full(len(stacked), np.nan)
    for current in np.unique(year)[1:]:
        past, now = year < current, year == current
        beta, *_ = np.linalg.lstsq(x[past], target[past], rcond=None)
        rest[now] = target[now] - x[now] @ beta
    return pd.Series(rest, stacked.index).unstack().reindex(index=y.index, columns=y.columns)
