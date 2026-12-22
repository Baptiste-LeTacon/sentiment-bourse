"""From dated texts to a signal known before the session it is used in."""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_TEXTS = 3
HISTORY = 60
MIN_HISTORY = 20


def news_session(days: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """First session strictly after each UTC news day (its file is published overnight)."""
    return _session(days, sessions, side="right")


def tweet_session(times: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """Session a tweet can be used in: the same day before 09:00 New York time, else the next.

    Adding 15 hours to the New York clock moves 09:00 to midnight, so the date alone
    then tells which session comes first.
    """
    local = times.dt.tz_convert("America/New_York").dt.tz_localize(None)
    return _session((local + pd.Timedelta(hours=15)).dt.normalize(), sessions, side="left")


def _session(days: pd.Series, sessions: pd.DatetimeIndex, side: str) -> pd.Series:
    values = days.to_numpy().astype("datetime64[ns]")
    position = np.searchsorted(sessions.to_numpy().astype("datetime64[ns]"), values, side=side)
    known = position < len(sessions)
    result = pd.Series(pd.NaT, index=days.index, dtype="datetime64[ns]")
    result[known] = sessions[position[known]]
    return result


def aggregate(
    session: pd.Series,
    key: pd.Series,
    tone: pd.Series,
    count: pd.Series,
    sessions: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean tone (weighted by number of texts) and number of texts, session x key."""
    table = pd.DataFrame({"session": session, "key": key, "sum": tone * count, "count": count})
    grouped = table.dropna(subset=["session"]).groupby(["session", "key"])[["sum", "count"]].sum()
    counts = grouped["count"].unstack().reindex(sessions)
    return grouped["sum"].unstack().reindex(sessions) / counts, counts.fillna(0)


def abnormal(tone: pd.DataFrame, count: pd.DataFrame) -> pd.DataFrame:
    """Tone compared with its own recent past, in standard deviations.

    The mean and deviation use the previous 60 sessions only, never the current one.
    """
    kept = tone.where(count >= MIN_TEXTS)
    past = kept.shift(1).rolling(HISTORY, min_periods=MIN_HISTORY)
    return (kept - past.mean()) / past.std().replace(0, np.nan)


def returns(opens: pd.DataFrame, closes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Daily return and its two halves: the night (close to open) and the day."""
    return {
        "daily": closes / closes.shift(1) - 1,
        "night": opens / closes.shift(1) - 1,
        "day": closes / opens - 1,
    }
