"""Run the second study, described in docs/PROTOCOL_2.md: does the news announce risk?

python studies/run_risk.py    about 2 min the first time, to download the prices
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from sentiment_bourse import prices, risk, signals, stats
from sentiment_bourse.gdelt import MARKET
from sentiment_bourse.universe import TICKERS

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "prices"
RESULTS = ROOT / "studies" / "results"
START, END = "2012-01-01", "2026-12-22"
HOLDOUT, FORECASTS = "2020-01-01", "2016-01-01"
LAGS = 10
OFFSETS = range(-5, 6)
SIGNALS = ["tone", "attention"]
SPIKE = 1.0  # last session at least e times riskier than the month


def news(sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tone and attention for the market, attention for companies, one row per session."""
    table = pd.read_csv(ROOT / "data" / "gdelt_daily.csv.gz", parse_dates=["day"])
    session = signals.news_session(table["day"], sessions)
    tone, count = signals.aggregate(
        session, table["key"], table["tone"], table["articles"], sessions
    )
    days = pd.date_range(table["day"].min(), table["day"].max())
    articles = table.pivot(index="day", columns="key", values="articles").reindex(days)
    served = signals.news_session(pd.Series(days), sessions)
    logs = np.log(articles[[MARKET]])
    followed = articles.reindex(columns=TICKERS).fillna(0).where(articles[MARKET].notna(), axis=0)
    market = pd.DataFrame(
        {
            "tone": signals.abnormal(tone, count)[MARKET],
            "attention": risk.to_sessions(risk.attention(logs), served, sessions)[MARKET],
        }
    )
    companies = risk.to_sessions(risk.company_attention(followed), served, sessions)
    return market, companies


def both_periods(measure) -> dict:
    """`measure` maps a period (a slice of dates) to an Estimate."""
    before = slice(None, pd.Timestamp(HOLDOUT) - pd.Timedelta(days=1))
    return {
        "main": measure(slice(None)).as_dict(),
        "before": measure(before).as_dict(),
        "holdout": measure(slice(HOLDOUT, None)).as_dict(),
    }


def placebo(y: pd.Series, signal: pd.Series, controls: pd.DataFrame) -> dict:
    ready = pd.concat([y.rename("y"), signal.rename("s"), controls], axis=1).dropna()
    columns = list(controls)
    return stats.placebo(lambda s: risk.partial(ready["y"], s, ready[columns], LAGS).t, ready["s"])


def market_study() -> tuple[dict, pd.DataFrame]:
    bars = prices.load_bars("SPY", START, END, CACHE)
    vix = prices.load_bars("^VIX", START, END, CACHE)["close"]
    sessions = bars.index
    signal, _ = news(sessions)
    # In units of one standard deviation, so that the two coefficients can be compared
    signal = signal / signal.std()
    variance = risk.session_variance(bars)
    y = np.log(variance)
    past = risk.past_risk(bars).assign(break_=risk.after_break(sessions))
    reference = past.assign(vix=np.log(vix.reindex(sessions)).shift(1))
    nothing = past[[]]
    opening = reference.assign(jump=np.log(risk.night_jump(bars) ** 2 + risk.FLOOR))

    # Added after the first results: see the end of the protocol
    falls = reference.join(risk.past_falls(bars))

    out: dict = {"n_sessions": len(signal.dropna())}
    for name in SIGNALS:
        s = signal[name]

        def coefficient(period, controls=reference, target=y, lags=LAGS, s=s):
            return risk.partial(target[period], s[period], controls[period], lags)

        out[name] = both_periods(coefficient) | {
            "without_vix": coefficient(slice(None), past).as_dict(),
            "without_controls": coefficient(slice(None), nothing).as_dict(),
            "after_opening": coefficient(slice(None), opening).as_dict(),
            "after_falls": both_periods(partial(coefficient, controls=falls)),
            "horizons": {
                str(h): coefficient(
                    slice(None),
                    target=np.log(variance.rolling(h).mean().shift(1 - h)),
                    lags=h + LAGS,
                ).as_dict()
                for h in (5, 21)
            },
            "profile": {
                str(k): coefficient(slice(None), nothing, y.shift(-k)).as_dict() for k in OFFSETS
            },
            "placebo": placebo(y, s, reference),
        }

    # Every model is fitted and judged on the same sessions
    ready = pd.concat([y, reference, signal], axis=1).notna().all(axis=1)
    models = {
        "reference": reference,
        "tone": reference.join(signal["tone"]),
        "attention": reference.join(signal["attention"]),
        "both": reference.join(signal),
        "past_only": past,
        "past_and_news": past.join(signal),
        "falls": falls,
        "falls_and_news": falls.join(signal),
    }
    forecasts = pd.DataFrame(
        {m: risk.expanding_forecast(y[ready], x[ready], FORECASTS) for m, x in models.items()}
    )
    loss = forecasts.apply(lambda f: risk.qlike(variance.reindex(f.index), f))
    gain = loss.rsub(loss["reference"], axis=0)
    out["forecast"] = {
        "loss": loss.mean().to_dict(),
        "gain": {m: stats.mean(gain[m], LAGS).as_dict() for m in ("both", "tone", "attention")},
        "gain_without_vix": stats.mean(loss["past_only"] - loss["past_and_news"], LAGS).as_dict(),
        "gain_of_falls": stats.mean(gain["falls"], LAGS).as_dict(),
        "gain_after_falls": stats.mean(loss["falls"] - loss["falls_and_news"], LAGS).as_dict(),
        "gain_by_year": gain["both"].groupby(gain.index.year).mean().to_dict(),
        "from": str(loss.index[0].date()),
        "to": str(loss.index[-1].date()),
    }
    return out, forecasts.assign(realised=variance)


def company_study() -> dict:
    tables = {t: prices.load_bars(t, START, END, CACHE) for t in TICKERS}
    sessions = prices.load_bars("SPY", START, END, CACHE).index
    _, watched = news(sessions)
    y = pd.DataFrame({t: np.log(risk.session_variance(b)) for t, b in tables.items()})
    past = {t: risk.past_risk(b) for t, b in tables.items()}
    features = {k: pd.DataFrame({t: past[t][k] for t in TICKERS}) for k in ("d", "w", "m")}
    flag = risk.after_break(sessions)
    features["break"] = pd.DataFrame({t: flag for t in TICKERS})
    y = y.reindex(sessions)
    rest = risk.surprise(y, {k: v.reindex(sessions) for k, v in features.items()})
    ic = stats.rank_ic(watched, rest)
    # Added after the first results: was there a sudden burst of risk in the last 5 sessions?
    burst = (features["d"] - features["m"]).reindex(sessions).rolling(5).max() >= SPIKE
    raw = stats.rank_ic(watched, y)
    return both_periods(lambda period: stats.mean(ic[period], LAGS)) | {
        "without_controls": stats.mean(raw, LAGS).as_dict(),
        "after_burst": stats.mean(stats.rank_ic(watched.where(burst), rest), LAGS).as_dict(),
        "no_burst": stats.mean(stats.rank_ic(watched.where(~burst), rest), LAGS).as_dict(),
        "profile": {
            str(k): stats.mean(stats.rank_ic(watched, rest.shift(-k)), LAGS).as_dict()
            for k in OFFSETS
        },
        "names_per_day": float((watched.notna() & rest.notna()).sum(axis=1)[ic.notna()].median()),
        "n_sessions": int(ic.notna().sum()),
    }


def verdicts(out: dict) -> dict:
    """The decision rule of the protocol."""
    p = {name: out[name]["main"]["p"] for name in (*SIGNALS, "companies")}
    p["forecast"] = out["forecast"]["gain"]["both"]["p"]
    adjusted = stats.holm(p)
    result = {}
    for name, value in adjusted.items():
        if name == "forecast":
            yes = value < 0.05 and out["forecast"]["gain"]["both"]["value"] > 0
        else:
            main, held = out[name]["main"], out[name]["holdout"]
            yes = value < 0.05 and held["p"] < 0.05 and main["value"] * held["value"] > 0
        result[name] = {"holm": value, "yes": bool(yes)}
    return result


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    out, forecasts = market_study()
    out["companies"] = company_study()
    out["verdicts"] = verdicts(out)
    (RESULTS / "risk.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    forecasts.dropna().rename_axis("session").to_csv(
        RESULTS / "risk_forecasts.csv.gz", float_format="%.5g"
    )
    for name in (*SIGNALS, "companies"):
        e, h = out[name]["main"], out[name]["holdout"]
        print(f"{name:10s} {e['value']:+.4f} t {e['t']:+.2f}  2020-26 t {h['t']:+.2f}")
    print("forecast", out["forecast"]["loss"], out["forecast"]["gain"]["both"])
    print(out["verdicts"])


if __name__ == "__main__":
    main()
