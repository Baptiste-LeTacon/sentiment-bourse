import numpy as np
import pandas as pd
import pytest

from sentiment_bourse import risk, signals

SESSIONS = pd.bdate_range("2015-01-01", periods=1500)


def bars(rng, n=300, sigma=0.01, steps=390):
    path = np.cumsum(rng.normal(0, sigma / np.sqrt(steps), (n, steps)), axis=1)
    path = np.column_stack([np.zeros(n), path])
    table = {"open": path[:, 0], "high": path.max(1), "low": path.min(1), "close": path[:, -1]}
    table = np.exp(pd.DataFrame(table, index=pd.bdate_range("2020-01-01", periods=n)))
    return table.assign(adjusted=table["close"])


def test_session_variance_finds_the_true_variance():
    estimate = risk.session_variance(bars(np.random.default_rng(0), n=4000)).mean()
    # A path seen 390 times a day misses part of the extremes, so slightly less than 1e-4
    assert estimate == pytest.approx(1e-4, rel=0.12)


def test_a_dividend_is_not_a_night_jump():
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])
    table = pd.DataFrame(
        {"open": [100.0, 98.0], "close": [100.0, 98.0], "adjusted": [98.0, 98.0]}, index=index
    )
    assert risk.night_jump(table).iloc[1] == pytest.approx(0)


def test_past_risk_of_a_session_ignores_that_session():
    table = bars(np.random.default_rng(1))
    before = risk.past_risk(table)
    changed = table.copy()
    changed.iloc[200:] *= [1, 1.5, 0.5, 1.2, 1.2]
    after = risk.past_risk(changed)
    pd.testing.assert_frame_equal(before.iloc[:201], after.iloc[:201])
    assert not np.allclose(before.iloc[201], after.iloc[201])


def test_past_falls_keep_only_falls_and_stop_the_day_before():
    index = pd.bdate_range("2024-01-01", periods=4)
    table = pd.DataFrame({"adjusted": np.exp([0.0, -0.1, 0.1, 0.1])}, index=index)
    assert risk.past_falls(table)["fall_1"].iloc[2:].tolist() == pytest.approx([-0.1, 0.0])


def test_attention_removes_the_weekday_and_never_reads_the_future():
    days = pd.date_range("2020-01-01", periods=400)
    logs = pd.DataFrame({"m": np.where(days.day_of_week >= 5, 7.0, 8.0)}, index=days)
    assert risk.attention(logs).dropna().abs().max().item() == pytest.approx(0)
    changed = logs.copy()
    changed.iloc[300:] += 5
    seen = risk.attention(changed)
    pd.testing.assert_frame_equal(risk.attention(logs).iloc[:300], seen.iloc[:300])
    assert seen.iloc[300].item() == risk.LIMIT
    with pytest.raises(ValueError):
        risk.attention(logs.drop(days[5]))


def test_rarely_followed_companies_are_left_out():
    days = pd.date_range("2020-01-01", periods=200)
    articles = pd.DataFrame({"BIG": 10.0, "SMALL": 1.0}, index=days)
    result = risk.company_attention(articles)
    assert result["SMALL"].isna().all() and result["BIG"].notna().sum() > 100


def test_weekend_news_is_averaged_for_monday():
    sessions = pd.to_datetime(["2024-01-05", "2024-01-08"])
    days = pd.date_range("2024-01-05", "2024-01-07")
    daily = pd.DataFrame({"m": [1.0, 2.0, 6.0]}, index=days)
    used = signals.news_session(pd.Series(days), pd.DatetimeIndex(sessions))
    assert risk.to_sessions(daily, used, sessions)["m"].iloc[1] == 3


def test_partial_equals_the_full_regression_of_statsmodels_style():
    rng = np.random.default_rng(2)
    controls = pd.DataFrame(rng.normal(size=(1500, 2)), index=SESSIONS, columns=["a", "b"])
    signal = 0.7 * controls["a"] + rng.normal(size=1500)
    y = 0.3 * signal + controls["a"] - controls["b"] + rng.normal(size=1500)
    x = np.column_stack([np.ones(1500), signal, controls])
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    inverse, score = np.linalg.inv(x.T @ x), x * (y.to_numpy() - x @ beta)[:, None]
    white = np.sqrt((inverse @ score.T @ score @ inverse)[1, 1])
    found = risk.partial(y, signal, controls, lags=0)
    assert found.value == pytest.approx(beta[1])
    assert found.error == pytest.approx(white)


def persistent_market(rng, effect, n=1500):
    """Log risk with a memory, an option index that sees it, and news that follows it."""
    news_own = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.9 * y[t - 1] + effect * news_own[t] + rng.normal(0, 0.5)
    y = pd.Series(y, SESSIONS[:n])
    past = pd.DataFrame({"d": y.shift(1), "w": y.shift(1).rolling(5).mean()})
    news = 0.8 * y.shift(1) + pd.Series(news_own, y.index)
    return y, news, past


def test_news_that_only_follows_risk_is_not_a_discovery():
    rng = np.random.default_rng(3)
    p, raw = [], []
    for _ in range(300):
        y, news, past = persistent_market(rng, effect=0.0)
        p.append(risk.partial(y, news, past, lags=10).p)
        raw.append(risk.partial(y, news, past[[]], lags=10).p)
    assert np.mean(np.array(p) < 0.05) < 0.09
    assert np.mean(np.array(raw) < 0.05) > 0.95  # without controls, always "significant"


def test_news_with_its_own_effect_is_found_and_improves_the_forecast():
    rng = np.random.default_rng(4)
    y, news, past = persistent_market(rng, effect=0.15)
    assert risk.partial(y, news, past, lags=10).t > 4
    start = str(SESSIONS[700].date())
    plain = risk.qlike(np.exp(y), risk.expanding_forecast(y, past, start)).mean()
    better = risk.expanding_forecast(y, past.assign(news=news), start)
    assert risk.qlike(np.exp(y), better).mean() < plain


def test_a_forecast_never_reads_the_future():
    y, news, past = persistent_market(np.random.default_rng(5), effect=0.1)
    features = past.assign(news=news)
    start = str(SESSIONS[1000].date())
    changed = y.copy()
    changed.iloc[1200:] += 3
    a = risk.expanding_forecast(y, features, start)
    b = risk.expanding_forecast(changed, features, start)
    pd.testing.assert_series_equal(a.iloc[:200], b.iloc[:200])


def test_forecast_of_a_variance_is_not_biased_by_the_logarithm():
    rng = np.random.default_rng(6)
    y = pd.Series(rng.normal(0, 1, 1500), SESSIONS)
    forecast = risk.expanding_forecast(y, pd.DataFrame(index=SESSIONS), str(SESSIONS[1400].date()))
    assert forecast.mean() == pytest.approx(np.exp(0.5), rel=0.1)


def test_surprise_uses_earlier_years_only():
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.normal(size=(1500, 30)), index=SESSIONS)
    y = 0.5 * x + rng.normal(0, 0.1, x.shape)
    rest = risk.surprise(y, {"x": x})
    assert rest.loc["2015"].isna().all().all()
    assert rest.loc["2016":].stack().std() == pytest.approx(0.1, rel=0.03)
    changed = y.copy()
    changed.loc["2018":] += 9
    again = risk.surprise(changed, {"x": x})
    pd.testing.assert_frame_equal(rest.loc[:"2017"], again.loc[:"2017"])


def test_qlike_is_smallest_for_the_truth():
    truth = pd.Series([1.0, 2.0])
    assert risk.qlike(truth, truth).sum() == 0
    assert risk.qlike(truth, truth / 2).sum() > risk.qlike(truth, truth * 2).sum()
