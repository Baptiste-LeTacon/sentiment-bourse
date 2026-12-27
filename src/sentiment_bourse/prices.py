"""Daily adjusted prices from Yahoo Finance."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1={}&period2={}&interval=1d"


def parse_bars(payload: dict) -> pd.DataFrame:
    """Prices as quoted, plus the adjusted close, by session date in the exchange's time zone."""
    result = payload["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    index = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert(result["meta"]["exchangeTimezoneName"])
        .tz_localize(None)
        .normalize()
    )
    return pd.DataFrame(
        {
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "adjusted": result["indicators"]["adjclose"][0]["adjclose"],
        },
        index=index,
        dtype=float,
    )


def parse_chart(payload: dict) -> pd.DataFrame:
    """Adjusted open and close, by session date."""
    table = parse_bars(payload)[["open", "close", "adjusted"]].dropna()
    # The same factor corrects both prices, so open-to-close returns are left unchanged
    return pd.DataFrame(
        {"open": table["open"] * table["adjusted"] / table["close"], "close": table["adjusted"]}
    )


def fetch(ticker: str, start: str, end: str, parse=parse_chart, attempts: int = 5) -> pd.DataFrame:
    begin, stop = (int(pd.Timestamp(d, tz="UTC").timestamp()) for d in (start, end))
    request = urllib.request.Request(
        URL.format(urllib.parse.quote(ticker), begin, stop), headers={"User-Agent": "Mozilla/5.0"}
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return parse(json.load(response))
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == attempts - 1:
                raise
            time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


def load(
    tickers: list[str], start: str, end: str, cache: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adjusted open and close, one column per ticker, kept in `cache` between runs."""
    cache.mkdir(parents=True, exist_ok=True)
    opens, closes = {}, {}
    for ticker in tickers:
        path = cache / f"{ticker}_{start}_{end}.csv"
        if path.exists():
            table = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            table = fetch(ticker, start, end)
            table.to_csv(path)
            time.sleep(0.3)
        opens[ticker], closes[ticker] = table["open"], table["close"]
    return pd.DataFrame(opens).sort_index(), pd.DataFrame(closes).sort_index()


def load_bars(ticker: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Open, high, low, close and adjusted close of one ticker, kept in `cache`."""
    path = cache / f"bars_{ticker}_{start}_{end}.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        fetch(ticker, start, end, parse_bars).to_csv(path)
        time.sleep(0.3)
    return pd.read_csv(path, index_col=0, parse_dates=True).dropna()
