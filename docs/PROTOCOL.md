# Protocol, written before seeing the results

This file was committed to the git history before the tone of the news was first matched with
prices. Its purpose is to avoid picking, after the fact, the setting that gives the best-looking
result. Every deviation is noted at the end.

*Translated from French on 23 December 2026, after the results, with no change to the rules. The
version committed beforehand is
[in the git history](https://github.com/Baptiste-LeTacon/sentiment-bourse/commit/2e923ee).*

## Question

Does the tone of the news or of social media announce the next move of the stock market, or does
it only describe a move that has already happened?

## Data

| Source | Period | Content |
|---|---|---|
| GDELT, Global Knowledge Graph 1.0 | April 2013 to December 2026 | tone of every article on the "stock market" theme, by UTC day |
| StockNet | January 2014 to March 2016 | timestamped tweets on 87 US stocks |
| Yahoo Finance | 2013 to 2026 | adjusted open and close prices (SPY and large companies) |

The prices used with the tweets are those supplied with StockNet, which also include companies
that have disappeared since 2017.

## What was known, and when

- GDELT's file for day *d* is published around 07:00 UTC on day *d+1*, before New York opens. It
  is therefore used for the first session after *d*. News from Friday, Saturday and Sunday is
  used for Monday.
- A tweet written before 09:00 New York time is used for the same day's session. After 09:00, it
  is used for the next session.
- The signal is compared with the return **from open to close**. The jump between the previous
  close and the open is measured separately, because nobody can earn it by buying at the open.

## Signal

Mean tone over the window, minus the mean of the previous 60 sessions, divided by their standard
deviation. At least 3 articles or tweets are required in the window, and 20 sessions of history.
None of these numbers will be optimised.

GDELT tone: percentage of positive words minus percentage of negative words, as supplied. Tone
of a tweet: VADER extended with a short list of stock market words fixed in the code. Repeated
texts and tweets mentioning more than 5 stocks are removed.

## Three main tests

1. **Market**: slope of SPY's return on the tone of the market.
2. **Companies, news**: rank correlation, each day, between the tone of companies and their
   return; its mean is tested. 20 companies are required.
3. **Companies, tweets**: the same test on StockNet.

Newey-West standard errors with 5 lags, Holm correction over the three tests.

**Decision rule.** We say that tone "announces" the stock market if the test remains significant
at 5% after Holm. For the two GDELT tests, the effect must also keep its sign and remain
significant at 5% over 2020-2026, a period examined separately.

## Secondary analyses, reported whatever the result

- Profile over time: the same measure from 5 sessions before to 5 sessions after.
- Placebo: the signal is forcibly shifted in time, 1,000 times.
- Strategy: each day, buy the most positive fifth and sell the most negative, from open to
  close, with 0, 2 and 5 basis points per trade.
- Learned model: a ridge regression on the words of the tweets, trained on 2014, judged on
  January 2015 to March 2016.

## Deviations from the protocol

1. **Tweets: 10 companies per day instead of 20.** The median day in StockNet has only about 15
   stocks with at least 3 tweets, so the threshold of 20 discarded most sessions. Decided by
   counting tweets, before any matching with returns.
