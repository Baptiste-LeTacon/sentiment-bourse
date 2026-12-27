# sentiment-bourse

**Does the tone of the news announce stock market moves, or does it only describe them?**
(*Bourse* is French for stock market.)

The answer from 28 million articles (2013-2026) and 91,000 tweets (2014-2016): **it describes
them.** Tone clearly follows the price moves of previous days. Once that tone is known, it says
nothing measurable about the next session, neither for the market nor for choosing between
large US companies.

A second study asks about risk instead of direction: **bad news does announce a slightly more
turbulent session, but too little to forecast better.** [Go to that study](#does-the-news-announce-risk).

![Link between tone and returns, session by session](docs/img/timing.png)

*Each point measures the link between tone and the return of one session, with its 95%
confidence interval. On the left, in orange, the sessions already past. In blue, the first
session on which one can act.*

## The three tests

The protocol was [written and committed before the results](docs/PROTOCOL.md).

| Test | Effect on the next session | 95% interval | *t* | *p* after Holm |
|---|---|---|---|---|
| Market tone, on SPY | −0.3 bp per standard deviation | −2.7 to +2.1 | −0.2 | 1.00 |
| News, across companies | correlation of +0.3% | −0.3 to +0.8 | 0.9 | 1.00 |
| Tweets, across companies | correlation of +0.2% | −3.1 to +3.5 | 0.1 | 1.00 |

One basis point (bp) is 0.01%. For comparison, the same difference in tone goes with a market
that had already risen by 23 bp two sessions earlier (*t* = 12).

"Nothing measurable" does not mean "exactly zero". With an 80% chance of seeing it, the study
would have detected an effect of about 3.5 bp per day on SPY, or a correlation of 0.8% across
companies for the news. For tweets the limit is much higher, close to 5%: that test can only
rule out a strong effect.

## Does the news announce risk?

The size of the next move is easier to forecast than its direction, and two good forecasts already
exist: past volatility and the VIX, the price of insurance on the S&P 500. The question is what
the news adds to them. The [second protocol](docs/PROTOCOL_2.md) was also committed before the
results.

![Extra risk that goes with the news, depending on what is already known](docs/img/risk.png)

*Extra variance in the next session, from open to close, for one standard deviation of each
signal, with its 95% interval. Most of the link disappears once past volatility is known.*

| Test | Result | *t* | *p* after Holm | 2020-2026 alone | Answer |
|---|---|---|---|---|---|
| Tone, market | +8% variance when tone is worse | 4.7 | < 0.001 | *t* = 3.4 | **yes** |
| Attention, market | +4% variance when articles are more numerous | 2.6 | 0.018 | *t* = 1.3 | not shown |
| Forecast with both | error 0.9% smaller | 2.0 | 0.042 | | **yes**, barely |
| Attention, across companies | correlation of −0.8% | −3.0 | 0.008 | *t* = −3.6 | see below |

**The check that changes the reading.** Risk rises more after a fall than after a rise, and our
reference had left that out. Tone gets worse when prices fall, so it was partly repeating it. Once
the falls of the last day, week and month are added, bad tone still goes with 5% more variance
(*t* = 2.9), but the news no longer improves the forecast (*t* = 1.0). Those falls alone
improve it by 2%. This check was added after the results, and we trust it more than the first
answer.

**The company test does not say what its *p*-value suggests.** The sign is the opposite of the one
expected: companies in the news are *calmer* than forecast. This comes from days that follow a
sudden burst of risk, such as earnings: the model expects turbulence to last, and it does not.
Without such a burst in the last 5 sessions, the sign flips (+2.0%, *t* = 5.9). We draw no
conclusion from it.

## Three traps the study makes visible

**Confusing the day of the news with the day after.** On the same day, the correlation between
tweets and returns is 6.8% (*t* = 4.6). Misdating the texts by a few hours is enough to
"discover" a strategy that does not exist.

**Stopping at a favourable period.** From 2013 to 2019, the tone of the news seems to predict
the winning companies (*t* = 2.1, *p* = 0.04). From 2020 to 2026, the effect changes sign
(*t* = −0.7). That is what the held-out period is for.

**Judging a model on what it has already read.** A model that learns by itself which words
"push prices up" reaches a 34% correlation on 2014, its training year, then 0.2% on what
follows. Among its favourite words: *merck*, *june* and *awesome*.

## And in money?

Every day, buy at the open the fifth of companies with the most positive tone, sell short the
most negative fifth, and close everything at the close.

| Cost per trade | Mean gain per day | Sharpe ratio |
|---|---|---|
| 0 bp | +0.1 bp | 0.02 |
| 2 bp | −7.9 bp | −1.98 |
| 5 bp | −19.9 bp | −4.99 |

There is nothing to earn even without costs. With four trades a day, costs do the rest.

## How it works

1. **Measure the tone.** For articles, GDELT takes the percentage of positive words minus the
   percentage of negative words. For tweets, the VADER dictionary is extended with stock market
   words (*bullish*, *downgrade*...).
2. **Date honestly.** GDELT's file for a given day is published around 07:00 UTC the next day:
   it is used for the session that follows. A tweet counts for the same day's session if it was
   written before 09:00 in New York.
3. **Compare with the recent past.** The signal is the day's tone minus its average over 60
   sessions, divided by its standard deviation. A company that is always criticised is
   therefore not negative by nature; only the change counts.
4. **Test.** For the market, a regression. Across companies, one rank correlation per day,
   whose mean is tested. Newey-West standard errors account for the fact that neighbouring days
   look alike, and the Holm correction for the fact that three tests are run.
5. **Check with a placebo.** The signal is shifted in time at random 1,000 times. The real
   signal does no better than these fake ones (*p* of 0.80, 0.33 and 0.92).

## Limits

- **Large companies only.** They are the most closely followed, so the fastest to be corrected.
  [Lopez-Lira and Tang](https://arxiv.org/abs/2304.07619) find predictability mostly for small
  companies and bad news, and see it decline over time.
  [Heston and Sinha](https://www.federalreserve.gov/econresdata/feds/2016/files/2016048pap.pdf)
  find an effect lasting one to two days with a professional news feed.
- **Daily speed.** The study says nothing about the minutes that follow a news release.
- **A crude tone.** Counting words understands neither irony nor "less bad than expected". A
  language model such as FinBERT would be the next step.
- **Survivorship bias.** The list of 91 companies comes from the 2015 S&P 100, rebuilt by hand,
  without those that have disappeared since. The stocks followed with tweets all still existed
  in 2017, which leaves a smaller bias.
- **Risk is measured from daily prices.** The high and the low of the day give a good estimate, but
  minute-by-minute prices would give a better one.
- **Gaps.** GDELT has no file for 24 days out of 5,010, mostly in June 2025.

## Reproduce

```bash
pip install -e ".[dev]"
pytest
python studies/run.py       # about 1 min 30 s, downloads StockNet and the prices
python studies/run_risk.py  # second study, about 1 min
python studies/figures.py
```

GDELT's daily averages are in `data/`. To recompute them from the archive (about 180 GB read in
memory, 25 minutes on 4 cores): `python -m sentiment_bourse.gdelt`.

| File | Role |
|---|---|
| `gdelt.py`, `tweets.py`, `prices.py` | read the data |
| `universe.py` | recognise a company under its different names |
| `signals.py` | date the texts and build the signal |
| `stats.py` | tests, placebo and strategy |
| `learned.py` | model that learns the tone of words |
| `risk.py` | risk of a session, attention, forecasts |

## Sources

News: [The GDELT Project](https://www.gdeltproject.org/). Tweets:
[StockNet](https://github.com/yumoxu/stocknet-dataset) (Xu and Cohen, 2018, MIT licence).
Prices: Yahoo Finance. A learning project, not investment advice.
