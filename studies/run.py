"""Run the whole study described in docs/PROTOCOLE.md and save the numbers.

python studies/run.py            uses data/gdelt_daily.csv.gz, already in the repository
python -m sentiment_bourse.gdelt rebuilds that file from the GDELT archive (180 GB read)
"""

from __future__ import annotations

import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from sentiment_bourse import learned, prices, signals, stats, tweets
from sentiment_bourse.gdelt import MARKET
from sentiment_bourse.universe import TICKERS

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
RESULTS = ROOT / "studies" / "results"
START, END = "2013-04-01", "2026-12-22"
HOLDOUT = "2020-01-01"
OFFSETS = range(-5, 6)
COSTS = (0, 2, 5)
TWEET_NAMES = 10  # fewer stocks are discussed each day on Twitter; see the protocol


def stocknet() -> Path:
    """Folder of the StockNet dataset, downloaded once."""
    folder = CACHE / "stocknet"
    if not folder.exists():
        with urllib.request.urlopen(tweets.URL, timeout=300) as response:
            content = io.BytesIO(response.read())
        with tarfile.open(fileobj=content) as archive:
            archive.extractall(folder, filter="data")
    return next(folder.iterdir())


def news_ic(signal: pd.DataFrame, outcome: pd.DataFrame) -> stats.Estimate:
    return stats.mean(stats.rank_ic(signal, outcome))


def tweets_ic(signal: pd.DataFrame, outcome: pd.DataFrame) -> stats.Estimate:
    return stats.mean(stats.rank_ic(signal, outcome, TWEET_NAMES))


def profile(measure, signal, returns: dict) -> dict:
    """Same measure from 5 sessions before to 5 after; session 0 is split at the open."""
    result = {}
    for k in OFFSETS:
        if k == 0:
            result["night"] = measure(signal, returns["night"]).as_dict()
            result["day"] = measure(signal, returns["day"]).as_dict()
        else:
            result[str(k)] = measure(signal, returns["daily"].shift(-k)).as_dict()
    return result


def strategy(
    signal: pd.DataFrame, outcome: pd.DataFrame, min_names: int
) -> tuple[dict, pd.DataFrame]:
    daily = pd.DataFrame(
        {c: stats.long_short(signal, outcome, c, min_names=min_names) for c in COSTS}
    ).dropna()
    summary = {
        str(c): {
            "mean_bps": daily[c].mean() * 1e4,
            "t": stats.mean(daily[c]).t,
            "sharpe": stats.sharpe(daily[c]),
        }
        for c in COSTS
    }
    return summary, daily


def study(measure, signal, returns: dict) -> dict:
    ready = signal.dropna(how="all")
    return {
        "main": measure(signal, returns["day"]).as_dict(),
        "profile": profile(measure, signal, returns),
        "placebo": stats.placebo(lambda s: measure(s, returns["day"]).value, ready),
        "from": str(ready.index[0].date()),
        "to": str(ready.index[-1].date()),
    }


def halves(measure, signal, outcome) -> dict:
    cut = pd.Timestamp(HOLDOUT)
    return {
        "before": measure(signal[signal.index < cut], outcome).as_dict(),
        "holdout": measure(signal[signal.index >= cut], outcome).as_dict(),
    }


def news(results: dict, series: dict) -> None:
    table = pd.read_csv(ROOT / "data" / "gdelt_daily.csv.gz", parse_dates=["day"])
    opens, closes = prices.load(["SPY", *TICKERS], START, END, CACHE / "prices")
    sessions = opens.index
    session = signals.news_session(table["day"], sessions)
    tone, count = signals.aggregate(
        session, table["key"], table["tone"], table["articles"], sessions
    )
    signal = signals.abnormal(tone, count)
    returns = signals.returns(opens, closes)

    market = {name: r["SPY"] * 1e4 for name, r in returns.items()}
    results["market"] = study(stats.slope, signal[MARKET], market)
    results["market"] |= halves(stats.slope, signal[MARKET], market["day"])

    stocks = {name: r[TICKERS] for name, r in returns.items()}
    firms = signal.reindex(columns=TICKERS)
    results["news"] = study(news_ic, firms, stocks)
    results["news"] |= halves(news_ic, firms, stocks["day"])
    results["news"]["strategy"], series["news"] = strategy(firms, stocks["day"], stats.MIN_NAMES)
    results["news"]["names_per_day"] = float(firms.notna().sum(axis=1).median())

    results["data"] = {
        "articles": int(table.loc[table["key"] == MARKET, "articles"].sum()),
        "days": int((table["key"] == MARKET).sum()),
        "calendar_days": (table["day"].max() - table["day"].min()).days + 1,
    }
    pd.DataFrame({"tone": tone[MARKET], "spy": closes["SPY"]}).to_csv(
        RESULTS / "market_tone.csv", float_format="%.5f"
    )


def social(results: dict, series: dict) -> None:
    root = stocknet()
    opens, closes = tweets.load_prices(root)
    sessions = opens.index
    returns = signals.returns(opens, closes)
    data = tweets.load_tweets(root)
    kept = len(data)
    data["session"] = signals.tweet_session(data["time"], sessions)
    data = data.dropna(subset=["session"]).drop_duplicates(["ticker", "session", "text"])
    data["tone"] = tweets.score(data["text"])

    one = pd.Series(1, index=data.index)
    tone, count = signals.aggregate(data["session"], data["ticker"], data["tone"], one, sessions)
    signal = signals.abnormal(tone, count).loc["2014":"2016-04-01"]
    names = signal.columns.intersection(opens.columns)
    signal, returns = signal[names], {k: r[names] for k, r in returns.items()}
    results["tweets"] = study(tweets_ic, signal, returns)
    results["tweets"]["strategy"], series["tweets"] = strategy(signal, returns["day"], TWEET_NAMES)
    results["tweets"]["names_per_day"] = float(signal.notna().sum(axis=1).median())
    results["data"] |= {"tweets_read": kept, "tweets": len(data)}

    texts = learned.documents(data)
    target = (returns["day"].rank(axis=1, pct=True) - 0.5).stack()
    pairs = pd.concat({"text": texts, "target": target}, axis=1).dropna()
    when = pairs.index.get_level_values(0)
    train = pairs[(when >= "2014-01-01") & (when < "2015-01-01")]
    test = pairs[when >= "2015-01-01"]
    model = learned.fit(train["text"], train["target"])

    def fitted_ic(part: pd.DataFrame) -> dict:
        predicted = pd.Series(model.predict(part["text"]), part.index).unstack()
        return tweets_ic(predicted, returns["day"]).as_dict()

    results["learned"] = {
        "train": fitted_ic(train),
        "test": fitted_ic(test),
        "words": learned.strongest_words(model),
        "train_documents": len(train),
        "test_documents": len(test),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    series: dict = {}
    news(results, series)
    social(results, series)
    main_tests = {name: results[name]["main"]["p"] for name in ("market", "news", "tweets")}
    results["holm"] = stats.holm(main_tests)
    text = json.dumps(results, indent=1, default=float)
    (RESULTS / "study.json").write_text(text + "\n")
    for name, daily in series.items():
        daily.to_csv(RESULTS / f"strategy_{name}.csv", float_format="%.6f")
    print(text)
    assert np.isfinite(list(main_tests.values())).all()


if __name__ == "__main__":
    main()
