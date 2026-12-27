# Second protocol: does the news announce risk?

Written after the [first study](PROTOCOL.md), but before any comparison between the news and
volatility. The first study showed that tone does not announce the *direction* of the next
session. This one asks about its *size*. Any deviation is noted at the end.

## Question

Does the tone of the news, or the number of articles, say something about the risk of the next
session that the VIX and past prices do not already say?

The last part is the whole difficulty. News is worse and more abundant in turbulent times, and
turbulence lasts. A link between news and tomorrow's risk is therefore certain, and proves
nothing. Only what remains after the VIX and past volatility counts.

## What is already known

[Halouskova and Lyócsa (2025)](https://arxiv.org/abs/2503.19767) report that attention and
sentiment around US economic announcements improve volatility forecasts for 404 US stocks. A
positive result here would not be a discovery. What we add is the comparison with the VIX.

Before writing this, only the following was checked on the news data: number of articles per
weekday and per year, missing days, and number of companies covered. No price was loaded.

## Data

| Source | Period | Content |
|---|---|---|
| `data/gdelt_daily.csv.gz`, from the first study | April 2013 to December 2026 | number of articles and mean tone per UTC day, for the market and 91 companies |
| Yahoo Finance | 2012 to December 2026 | open, high, low, close of SPY and the 91 companies; close of the VIX |

## What was known, and when

- Everything is forecast for session *t*, from open to close.
- The news of UTC day *d* serves the first session after *d*, as in the first study. News of
  Friday, Saturday and Sunday serves Monday.
- The VIX and past volatility stop at the close of session *t* − 1.
- The night before *t* is not in the target: part of the news of day *d* has already moved
  prices during that night.

## Measures

- **Risk of a session**: Garman-Klass variance, computed from open, high, low and close. It is
  far less noisy than the square of one return. We work with its logarithm.
- **Tone**: the signal of the first study, unchanged (tone minus its mean over 60 sessions,
  divided by their standard deviation).
- **Attention**: logarithm of the number of articles of a day, minus its mean over the 12
  previous days of the same weekday (at least 6). There are three times fewer articles at
  weekends, and GDELT's volume changed in 2015. Values are limited to ±1, because the largest
  ones are outages and changes of source, not events. Over several days, the mean is taken.
- For a company, attention uses log(1 + articles), and requires at least 3 articles per day on
  average over the 84 previous days.

None of these numbers will be optimised.

## The reference to beat

A regression of the logarithm of risk on: the risk of the previous session, its mean over 5 and
over 21 sessions (HAR model, Corsi 2009; these three include the night), the logarithm of the
VIX, and an indicator for sessions that follow a weekend or a holiday.

## Four main tests

1. **Tone, market**: coefficient of tone when added to the reference, on SPY.
2. **Attention, market**: the same for attention, added alone.
3. **Useful forecast, market**: tone and attention added together. Each session from January 2016
   is forecast with past sessions only. QLIKE loss, Diebold-Mariano test against the reference.
4. **Attention, across companies**: each day, rank correlation between the attention given to
   companies and the part of their risk that the HAR model did not expect. That model is common
   to all companies and refitted every year on the previous years only. There is no VIX here:
   this test only measures what past prices do not say. 20 companies are required.

Two-sided tests, Newey-West errors with 10 lags, Holm correction over the four tests.

**Decision rule.** We say that the news "announces risk" for tests 1, 2 and 4 if the test is
significant at 5% after Holm, and if the effect keeps its sign and remains significant at 5% over
2020-2026 taken alone. We say that it is "useful for forecasting" only if test 3 is significant
after Holm, with a smaller loss. A coefficient can be significant without improving a forecast:
both answers are given.

## Secondary analyses, reported whatever the result

- The same coefficients without the VIX, then without any control, to see what the VIX absorbs.
- Profile over time: link between the signals and the risk of each session from 5 before to 5
  after, without controls.
- Mean risk over the next 5 and 21 sessions instead of one.
- The opening jump of session *t* added to the reference: does the news say more than the first
  price of the day?
- Placebo for tests 1 and 2: signal shifted in time 1,000 times.
- Test 3 for each signal alone, and by year.

## Checks before the results

- On simulated data where news has no effect of its own but follows past volatility, the tests
  must find nothing more often than 5% of the time. With an added effect, they must find it.
- Changing the future must change neither the signals nor the forecasts.

## Deviations from the protocol

1. **A check added after the results: recent falls.** The four tests were run exactly as written.
   Reading them, we saw that the reference had left out a well-known fact: risk rises more after a
   fall than after a rise. Since tone follows past prices, it could simply be reporting the fall.
   We added the falls of the last 1, 5 and 21 sessions to the reference, as in
   [Corsi and Renò (2012)](https://openaccess.city.ac.uk/id/eprint/4434/). This weakens the
   result, so it is shown next to it everywhere. Before settling on this published form, we tried
   other controls (signed returns, squares, years, weekdays, without spring 2020): the
   coefficient of tone stayed negative each time, with *t* between −2.2 and −4.3.
2. **A check added after the results: bursts of risk.** Test 4 came out with an unexpected sign.
   We split it according to whether the last 5 sessions held a burst of risk (last session at
   least *e* times the month's variance).
3. **3M is never recognised** in GDELT's organisation names, so it is absent from test 4.
