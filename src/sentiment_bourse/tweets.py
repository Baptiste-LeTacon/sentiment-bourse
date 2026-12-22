"""Tone of tweets about US stocks, from the StockNet dataset.

StockNet (Xu and Cohen, 2018, MIT licence): tweets citing one of 87 stocks, from
January 2014 to March 2016, with their exact time, and the matching daily prices.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

URL = "https://codeload.github.com/yumoxu/stocknet-dataset/tar.gz/refs/heads/master"
MAX_CASHTAGS = 5

# VADER was built for everyday language. These market words are missing from it or
# have another meaning there. Scale: -4 (very negative) to +4. Fixed before any result.
MARKET_WORDS = {
    "bullish": 2.5, "bull": 1.5, "bulls": 1.5, "calls": 1.0, "long": 1.0, "buy": 1.5,
    "buying": 1.5, "upgrade": 2.0, "upgraded": 2.0, "upgrades": 2.0, "outperform": 2.0,
    "beat": 1.5, "beats": 1.5, "breakout": 1.5, "rally": 1.5, "rallies": 1.5, "surge": 2.0,
    "surges": 2.0, "soars": 2.0, "jumps": 1.5, "rises": 1.0, "higher": 1.0, "undervalued": 1.5,
    "bearish": -2.5, "bear": -1.5, "bears": -1.5, "puts": -1.0, "short": -1.0, "sell": -1.5,
    "selling": -1.5, "downgrade": -2.0, "downgraded": -2.0, "downgrades": -2.0,
    "underperform": -2.0, "miss": -1.5, "misses": -1.5, "selloff": -2.0, "plunge": -2.5,
    "plunges": -2.5, "tumbles": -2.0, "slumps": -2.0, "falls": -1.0, "drops": -1.0,
    "lower": -1.0, "overvalued": -1.5, "lawsuit": -1.5, "recall": -1.5, "layoffs": -2.0,
    # Neutral on a trading desk, positive or negative in everyday English
    "share": 0.0, "shares": 0.0, "gross": 0.0, "crude": 0.0, "vice": 0.0,
}  # fmt: skip

_CASHTAG = re.compile(r"\$[A-Za-z][A-Za-z.\-]*")
_NOISE = re.compile(r"https?://\S+|@\w+|^RT\b:?")
_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    """Text without links, user names or the retweet mark."""
    return _SPACES.sub(" ", _NOISE.sub(" ", text)).strip(" :")


def make_analyzer() -> SentimentIntensityAnalyzer:
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(MARKET_WORDS)
    return analyzer


def load_tweets(root: Path) -> pd.DataFrame:
    """Columns ticker, time (UTC), text. Tweets citing many stocks at once are dropped."""
    rows = []
    for folder in sorted((root / "tweet" / "raw").iterdir()):
        for path in sorted(folder.iterdir()):
            for line in path.read_text().splitlines():
                tweet = json.loads(line)
                text = tweet["text"]
                if len({tag.upper() for tag in _CASHTAG.findall(text)}) <= MAX_CASHTAGS:
                    rows.append((folder.name, tweet["created_at"], clean(text)))
    tweets = pd.DataFrame(rows, columns=["ticker", "time", "text"])
    tweets["time"] = pd.to_datetime(tweets["time"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    return tweets


def score(texts: pd.Series) -> pd.Series:
    """Tone of each text, from -1 to +1. Cashtags are removed so they cannot score."""
    analyzer = make_analyzer()
    return texts.map(lambda t: analyzer.polarity_scores(_CASHTAG.sub(" ", t))["compound"])


def load_prices(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adjusted open and close, one column per ticker."""
    opens, closes = {}, {}
    for path in sorted((root / "price" / "raw").glob("*.csv")):
        table = pd.read_csv(path, index_col="Date", parse_dates=True)
        closes[path.stem] = table["Adj Close"]
        opens[path.stem] = table["Open"] * table["Adj Close"] / table["Close"]
    return pd.DataFrame(opens).sort_index(), pd.DataFrame(closes).sort_index()
