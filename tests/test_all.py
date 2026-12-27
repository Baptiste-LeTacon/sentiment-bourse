import numpy as np
import pandas as pd
import pytest

from sentiment_bourse import gdelt, learned, prices, signals, stats, tweets
from sentiment_bourse.universe import ALIASES, ticker_of

SESSIONS = pd.bdate_range("2020-01-01", periods=400)


def panel(rng, names=40):
    columns = [f"S{i}" for i in range(names)]
    return pd.DataFrame(rng.normal(size=(len(SESSIONS), names)), SESSIONS, columns)


# --- Company names


@pytest.mark.parametrize(
    "name, ticker",
    [
        ("apple inc", "AAPL"),
        ("exxon mobil corp", "XOM"),
        ("procter gamble co", "PG"),
        ("Goldman Sachs Group Inc", "GS"),
        ("target corp", "TGT"),
        ("target", None),
        ("applebee", None),
        ("johnson controls", None),
        ("", None),
    ],
)
def test_ticker_of(name, ticker):
    assert ticker_of(name) == ticker


def test_each_name_belongs_to_one_company():
    names = [name for group in ALIASES.values() for name in group]
    assert len(names) == len(set(names))


# --- GDELT


def line(articles, theme, organisations, tone):
    return f"20200101\t{articles}\t\t{theme}\t\t\t{organisations}\t{tone},1,2\t\t\t".encode()


def test_daily_tone_filters_weights_and_counts_a_company_once():
    lines = [
        b"DATE\tNUMARTS\tCOUNTS\tTHEMES\tLOCATIONS\tPERSONS\tORGANIZATIONS\tTONE",
        line(1, "ECON_STOCKMARKET;X", "apple inc;apple", 2.0),
        line(3, "ECON_STOCKMARKET", "apple inc;boeing", -2.0),
        line(9, "SPORT", "apple inc", 50.0),
        line(1, "ECON_STOCKMARKET", "", "not a number"),
        b"",
    ]
    assert gdelt.daily_tone(lines) == {"_MARKET": (4, -1.0), "AAPL": (4, -1.0), "BA": (3, -2.0)}


def test_combine_keeps_every_line(tmp_path):
    for day in range(1, 29):
        (tmp_path / f"2020-02-{day:02}.csv").write_text("AAPL,3,1.5\n_MARKET,9,-0.5")
    (tmp_path / "2020-02-29.csv").write_text("")  # day without a GDELT file
    gdelt.combine(tmp_path, tmp_path / "all.csv.gz")
    table = pd.read_csv(tmp_path / "all.csv.gz")
    assert len(table) == 56
    assert table.iloc[-1].tolist() == ["2020-02-28", "_MARKET", 9, -0.5]


# --- Dates: nothing may be used before it is known


def test_news_goes_to_the_next_session_and_weekend_to_monday():
    days = pd.Series(pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"]))
    result = signals.news_session(days, SESSIONS)
    assert list(result.dt.strftime("%m-%d")) == ["01-03", "01-06", "01-06", "01-06"]


def test_news_after_the_last_session_has_no_session():
    assert signals.news_session(pd.Series([SESSIONS[-1]]), SESSIONS).isna().all()


@pytest.mark.parametrize(
    "utc, session",
    [
        ("2020-01-06 13:59", "2020-01-06"),  # 08:59 in winter
        ("2020-01-06 14:00", "2020-01-07"),  # 09:00 in winter
        ("2020-07-06 12:59", "2020-07-06"),  # 08:59 in summer
        ("2020-07-06 13:00", "2020-07-07"),  # 09:00 in summer
        ("2020-01-03 22:00", "2020-01-06"),  # Friday evening
        ("2020-01-05 03:00", "2020-01-06"),  # Saturday evening in New York
    ],
)
def test_tweet_cutoff_is_nine_in_new_york(utc, session):
    times = pd.Series(pd.to_datetime([utc], utc=True))
    assert signals.tweet_session(times, SESSIONS)[0] == pd.Timestamp(session)


def test_changing_the_future_does_not_change_the_signal():
    tone = panel(np.random.default_rng(0))
    count = tone * 0 + 5
    before = signals.abnormal(tone, count)
    tone.iloc[200:] += 100
    pd.testing.assert_frame_equal(before.iloc[:200], signals.abnormal(tone, count).iloc[:200])


def test_abnormal_matches_the_formula_and_needs_enough_texts():
    tone = panel(np.random.default_rng(1))
    count = tone * 0 + 5
    count.iloc[150, 0] = 2
    result = signals.abnormal(tone, count)
    past = tone.iloc[40:100, 3]
    assert result.iloc[100, 3] == pytest.approx((tone.iloc[100, 3] - past.mean()) / past.std())
    assert np.isnan(result.iloc[150, 0])
    assert result.iloc[:20].isna().all().all()


def test_aggregate_weights_by_number_of_texts():
    day = pd.Series([SESSIONS[0]] * 2)
    tone, count = signals.aggregate(
        day, pd.Series(["A", "A"]), pd.Series([1.0, -1.0]), pd.Series([3, 1]), SESSIONS
    )
    assert tone.loc[SESSIONS[0], "A"] == 0.5
    assert count["A"].sum() == 4


def test_night_and_day_compound_to_the_daily_return():
    rng = np.random.default_rng(2)
    closes = np.exp(panel(rng) / 100).cumprod()
    opens = closes * np.exp(panel(rng) / 100)
    r = signals.returns(opens, closes)
    rebuilt = (1 + r["night"]) * (1 + r["day"]) - 1
    pd.testing.assert_frame_equal(rebuilt, r["daily"])


# --- Statistics


def test_newey_west_without_lags_is_the_white_error():
    rng = np.random.default_rng(3)
    x, y = pd.Series(rng.normal(size=500)), pd.Series(rng.normal(size=500))
    result = stats.slope(x, y, lags=0)
    design = np.column_stack([np.ones(500), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    inverse = np.linalg.inv(design.T @ design)
    white = inverse @ (design.T * (y - design @ beta).to_numpy() ** 2) @ design @ inverse
    assert result.value == pytest.approx(beta[1])
    assert result.error == pytest.approx(np.sqrt(white[1, 1]))


def test_autocorrelation_widens_the_error():
    noise = pd.Series(np.random.default_rng(4).normal(size=3000)).rolling(5).mean()
    assert stats.mean(noise).error > 1.5 * stats.mean(noise, lags=0).error


def test_rank_ic_equals_scipy_with_ties_and_gaps():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(5)
    a, b = panel(rng).round(0), panel(rng)
    b.iloc[0, :5] = np.nan
    expected = spearmanr(a.iloc[0, 5:], b.iloc[0, 5:]).statistic
    assert stats.rank_ic(a, b).iloc[0] == pytest.approx(expected)


def test_rank_ic_needs_twenty_names():
    rng = np.random.default_rng(6)
    assert stats.rank_ic(panel(rng, 19), panel(rng, 19)).isna().all()


def test_a_planted_effect_is_found_and_noise_is_not():
    rng = np.random.default_rng(7)
    signal, noise = panel(rng), panel(rng)
    assert stats.mean(stats.rank_ic(signal, 0.1 * signal + noise)).t > 5
    assert abs(stats.mean(stats.rank_ic(signal, noise)).t) < 2.5


def test_false_alarm_rate_is_close_to_five_percent():
    rng = np.random.default_rng(8)
    p = [stats.mean(pd.Series(rng.normal(size=400))).p for _ in range(1000)]
    assert 0.03 < np.mean(np.array(p) < 0.05) < 0.08


def test_holm():
    adjusted = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_placebo_separates_signal_from_noise():
    rng = np.random.default_rng(9)
    x = pd.Series(rng.normal(size=400), SESSIONS)
    y = 0.3 * x + pd.Series(rng.normal(size=400), SESSIONS)
    noise = pd.Series(rng.normal(size=400), SESSIONS)
    assert stats.placebo(lambda s: s.corr(y), x, draws=200)["p"] < 0.02
    assert stats.placebo(lambda s: s.corr(noise), x, draws=200)["p"] > 0.02


def test_long_short_return_and_costs():
    signal = pd.DataFrame([np.arange(20.0)], SESSIONS[:1])
    outcome = pd.DataFrame([np.where(np.arange(20) >= 16, 0.01, 0.0)], SESSIONS[:1])
    assert stats.long_short(signal, outcome, 0).iloc[0] == pytest.approx(0.01)
    assert stats.long_short(signal, outcome, 5).iloc[0] == pytest.approx(0.008)


# --- Tweets, prices, learned model


def test_clean_and_score():
    text = tweets.clean("RT @bob: $AAPL looks bullish http://t.co/x")
    assert text == "$AAPL looks bullish"
    good, bad = tweets.score(pd.Series([text, "$AAPL downgraded, bearish"]))
    assert good > 0 > bad


def test_parse_chart_adjusts_both_prices_and_dates_in_new_york():
    stamp = int(pd.Timestamp("2020-01-06 14:30", tz="UTC").timestamp())
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [stamp],
                    "meta": {"exchangeTimezoneName": "America/New_York"},
                    "indicators": {
                        "quote": [
                            {"open": [100.0], "high": [112.0], "low": [99.0], "close": [110.0]}
                        ],
                        "adjclose": [{"adjclose": [55.0]}],
                    },
                }
            ]
        }
    }
    table = prices.parse_chart(payload)
    assert table.index[0] == pd.Timestamp("2020-01-06")
    assert table.iloc[0].tolist() == pytest.approx([50.0, 55.0])


def test_learned_model_finds_the_words_that_pay():
    rng = np.random.default_rng(10)
    good = rng.random(400) > 0.5
    texts = pd.Series(np.where(good, "contract signed today", "fraud probe today"))
    model = learned.fit(texts, pd.Series(np.where(good, 1.0, -1.0)))
    words = learned.strongest_words(model, 2)
    assert set(words["positive"]) == {"contract", "signed"}
    assert set(words["negative"]) == {"fraud", "probe"}
