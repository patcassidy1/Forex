# Forex alert agent

Watches currency markets and flags moments that look favorable, both for
**converting money** (e.g. paying EUR/GBP/CAD costs from USD) and for
**trading** (technical signals on majors and crosses).

A scheduled Claude session runs it every 4 hours on weekdays and sends a push
notification to the Claude app when something fires.

> Informational signals only, not financial advice. The rules are mechanical
> and will produce false signals.

## Run it

No dependencies beyond Python 3.11+.

```bash
python -m forex_agent              # alerts for events in the last 4h
python -m forex_agent --snapshot   # plus current levels, trend and conversion rates
python -m forex_agent --json       # machine-readable report
python -m forex_agent --window-hours 72   # look further back
python -m unittest discover -s tests
```

## What it alerts on

Every rule tracks a *state*, and an alert fires only when the state changes
inside the check window. Each event is reported once, with nothing stored
between runs.

**Conversion timing** (`[[conversions]]` in `config.toml`). Rates are expressed as
"1 `have` buys X `want`", so higher is always better:

| Rule | Fires when | Strength |
|---|---|---|
| target | the rate reaches your `target` | 3 |
| best in N days | the rate beats every close in `lookback_days` | 3 |
| favorable | the rate enters the best `favorable_percentile`% of `lookback_days` | 2 |

**Trading signals** (`[trading]`) are rated 1 to 3, with +1 when the signal agrees with the broader trend:

| Rule | Fires when |
|---|---|
| Golden/death cross | 50-day SMA crosses the 200-day |
| Breakout | price breaks the 20-day high or low |
| Unusual move | the move over the window is more than 2.5x normal hourly volatility |
| Hourly EMA cross | 20-EMA crosses the 50-EMA on hourly bars |
| RSI | daily RSI enters overbought (70) or oversold (30) |
| Bollinger | price closes outside the 20-day, 2σ bands |

Trading signals below `min_trading_strength` (default 2) are listed as minor
and don't trigger a notification.

The trend column in `--snapshot` scores price vs. the 50/200-day SMAs, the SMA
cross and the hourly EMA cross, from -4 (strong downtrend) to +4.

## Placing trades on forex.com

Each trading alert includes a trade idea you can enter in the forex.com app:

```
[***] EUR/USD  bearish   Broke below the 20-day low (breakdown); aligned with the broader trend
      -> SELL idea: entry ~1.08401 | stop 1.09444 (104 pips) | target 1.06316 (209 pips)
```

* **Stop-loss** = 1.5 x the 14-day ATR (average daily range) from entry, so it
  sits outside normal day-to-day noise.
* **Take-profit** = 2 x the stop distance (1:2 risk/reward).
* **Size** (optional): set `account_size` and `risk_percent` under
  `[trade_plan]` to get a suggested size in units and lots (100,000 units =
  1 standard lot; forex.com's minimum is 1,000 units).

The agent never places trades. Prices come from Yahoo Finance mid-rates, so
re-check the live bid/ask in the app (forex.com's spread is a pip or more) and
adjust the levels before you place the order. In the app, attach the stop and
limit when you open the trade, or use a stop or limit entry order if price has
moved away from the alert.

## Backtesting

```bash
python -m forex_agent.backtest                 # every strategy x pair, ~10 years of daily data
python -m forex_agent.backtest --strategy rsi_reversal --pair GBP/JPY
```

Each trade is measured in R (profit divided by the amount risked), after the
spread and overnight financing. Results are split into in-sample (first 70%)
and out-of-sample (last 30%) periods. A rule passes only if it is profitable
in both. Random entries pass about 3 of 90 strategy-pair tests by luck, so a
handful of passes is weak evidence.

Findings as of December 2026 (2016-2026 data):

* None of the textbook rules (trend pullback, breakout, golden cross, RSI and
  Bollinger reversal) made money across pairs after costs.
* Buying USD on dips with a small target and no stop wins about 87% of the
  time but loses up to 13-16R on single trades. It performs the same as buying
  USD at random times with the same exits, so the high win rate comes from the
  payoff structure, not from timing skill.
* Slow trend-following (3-12 month momentum, volatility-sized) lost money too,
  in-sample and out-of-sample.

## "Out of whack" alerts

The best of the rules tested: when a pair's price is **4x its normal daily
range (ATR) away from its 50-day average**, betting on a move back toward the
average made about +0.12R per trade over 2016-2026 across 332 setups, but only
breakeven (0.00R) in the 2023-2026 test period. Treat these alerts as "this is
genuinely extreme", not as a proven edge. Moderately stretched prices (2-3x)
tended to keep going, so fading them lost money. That's why the alert waits for
the extreme.

Each alert shows:
* the entry, a stop 1.5 ATR beyond it, and a target at the 50-day average
* that pair's own history with the setup (how often it reached the average, average result)
* the nightly financing for that side, from your forex.com statements

Pairs at 3.5x ATR appear as a "watch level" minor signal without a notification.

`python -m forex_agent.outliers` (or `--brief` for outliers only) shows every pair's move today, over 5 days and
from its 50-day average, in multiples of its normal daily range, with that
pair's history after similar stretches. Timing check (2006-2026, 15 pairs):
after a pair is 3.5x stretched, it falls back one normal day's range within
5/10/20/40 days 34/49/64/74% of the time, versus 31/46/60/71% from any random
day. Half the time it first goes another normal day further. A big run doesn't
predict when the pullback comes.

## Big-week alert

`research/week_fade.py`: when a pair moves at least 3x its normal 5-day swing
(3-year volatility baseline) in 5 trading days, betting on a pullback for the
next 5 trading days made +0.35% a trade after spread and carry over 2010-2026
(185 setups, one per episode): +0.26% in-sample, +0.47% out-of-sample,
positive in 11 of 15 pairs, and random entries never matched it in 500 runs.
With a 2x ATR stop: +0.41% a trade, worst -4.7% (instead of -10.6% in March
2020). Caveats: the threshold was picked after a first look at the data; 4x+
weeks did worse (-0.36%); about 9 setups a year across all pairs, bunched in
turbulent years (2015, 2016, 2020, 2022). The agent alerts on it as
"BIG WEEK" with a 2x ATR stop and a 5-day time exit.

### Sizing and the paper-trade log

`python -m forex_agent --risk-usd 100` sizes every trade idea to lose about
$100 if the stop is hit, in forex.com's 1,000-unit steps (a stop too wide even
for 1,000 units says so). Crosses are converted to USD with the watched pairs.

`python -m forex_agent.journal --since 2026-01-01 --risk-usd 100` rebuilds a
paper-trade log of every big-week signal since that date, taken exactly by the
rules (entry at the day's close, 2x ATR stop, close after 5 trading days),
with each trade's pips and dollars and a running total in R (multiples of the
risk). Nothing is stored; it's recomputed from prices each run. Judge the
strategy after about 30 trades, not 3.

## Reviewing your own trades

`python -m forex_agent.review DIR [--brief] [--since YYYY-MM-DD]` reads the
forex.com monthly statement PDFs in DIR (needs `pdftotext`) and reports the
gain after financing vs deposits, the latest month vs earlier ones, results
by pair, and habit checks: trades held past 20 trading days (with estimated
financing), adding to a position that's losing, and the worst point vs
deposits. Keep the statements outside this public repo.

## Watching an open position

`python -m forex_agent.position --pair EUR/USD --side buy --units 5000 --entry 1.1600 --stop 1.1500 --target 1.1850 --opened 2026-01-05`
prints a status (OK, NEAR STOP, NEAR TARGET, STOP HIT?, TARGET HIT?, TIME
LIMIT SOON/REACHED), P&L, distances and the time-exit date. Position details
go on the command line (e.g. in the scheduled task), not in this public repo.

## Day- and week-trading pattern scan

`research/fetch.py` and `research/scan.py` test timing patterns on about 2.8
years of hourly data and 10 years of daily data, after spread (and financing
for multi-day holds). Results as of December 2026:

* **Intraday** (London-open breakout of the Asian range, first-hour momentum
  or reversal, Asian session predicting London, buying USD in fixed time
  windows): every pattern lost money after costs. Some have a real edge of
  1-1.5bp before costs, but forex.com spreads cost 1.2-7bp per round trip.
* **The dollar weakens in the New York afternoon** (17-21 UTC) against SEK,
  NOK and CHF, consistently in both periods, but the edge after spread is
  0.3-1.3bp a day (about 5 cents on a 5,000-unit position).
* **Weekly**: day-of-week, month-end flows, last week predicting next week,
  Monday gap fills and multi-day streaks all lost money or were inconsistent
  between periods.

### Carry (interest-rate differential)

`python -m forex_agent.carry` prints a monthly financing guide (which side of each pair earns or pays interest, information only); `research/carry_sweep.py` reruns the backtest. The strategy holds the higher-interest currency of each pair when the
rate gap is at least 1%. It rebalances monthly with equal-volatility sizing,
using OECD 3-month rates from FRED (lagged a month) and forex.com's financing
markup (about 1.3%/yr, estimated from your statements; tested at 0.75-2.5%).

* 2017-2026: +1.3%/yr at 2.9% volatility (Sharpe 0.47). Training years Sharpe
  0.32, out-of-sample (2024-2026) Sharpe 0.78. Max drawdown -5.5%.
* **Correction (Dec 2026):** extending the test back to 2008 with the same code
  and costs, carry lost about 2%/yr in 2008-2016 (Sharpe -0.50), mostly from
  price moves (the 2008 crash, the 2013-2015 emerging-market selloff), and is
  about -0.5%/yr over 2008-2026. Positive only since 2017. Treat it as
  unproven, not as the one approach that works.
* Caveat: US 3-month cash yields about 4.1% risk-free today.

### Six strategies from currency research

`python research/factors.py` (12 currencies vs USD, 2008-2026, monthly
rebalance, spread and carry costs, out-of-sample from April 2021, compared
with random portfolios of the same shape):

| Idea | 2008-2026 | In / out of sample (Sharpe) | Verdict |
|---|---|---|---|
| Carry, baseline | -0.5%/yr | -0.27 / +0.39 | Loses before 2021 |
| Carry, flat when VIX is high (monthly or daily) | -0.2%/yr | -0.26 / +0.59 | Slightly better than carry, no better than random flat months |
| Value (5-year real exchange rate) | -0.5%/yr (from 2012) | -0.02 / -0.67 | Fails |
| Cross-currency momentum, 3m / 12m | -1.7% / -1.4%/yr | negative both | Fails |
| Dollar carry | -2.1%/yr, -46% drawdown | -0.04 / -0.76 | Fails |
| Carry only after carry made money (3m) | +0.1%/yr | -0.05 / +0.38 | Small improvement, not significant |
| Short USD on Fed announcement days | +0.07%/trade | +0.10% / -0.01% | Worked before 2021, not since |

Inflation series from FRED (OECD) stop in 2024-2025 for most countries (Japan
2021); they are extended at their last 12-month rate. Fed meeting dates are
scraped from federalreserve.gov into `research/fomc_dates.json`.

### Band around the 6-month average

`python research/mean_band.py`: buy when price is K standard deviations below
its 6-month average, sell when above, exit back at the average (or after 40
days). Tested on 15 pairs, 2009-2026, after spread and carry, with and without
a "steady pair" filter (only when the prior 6 months were range-bound).

| Trigger | Trades | Net per trade | Out-of-sample | Random entries do as well |
|---|---|---|---|---|
| 1.5 sd | 1154 | -0.05% | +0.09% | 44% of the time |
| 2.0 sd | 757 | -0.01% | +0.24% | 24% |
| 2.0 sd, steady pairs only | 256 | +0.16% | +0.06% | 12% |
| 2.5 sd | 424 | -0.12% | +0.36% | 60% |

None passes. Only about half the trades made money; the rest drifted further
away. The steady filter helped a little but not reliably.

Holding longer (`python research/mean_band_hold.py`, 2 sd trigger): allowing
20 days -> 2 years raises the share that get back to the average from 9% to
67% (72% for steady pairs), but net per trade falls from about 0% to -1.1%.
The ones that don't come back lose 9-13% on average, the typical trade first
goes 2-4% against you, and carry costs pile up. Patience doesn't fix it.

### Month-end dollar flows

`python research/month_end.py` tests the documented month-end hedge
rebalancing effect on 7 major USD pairs, 2006-2026: if US stocks beat foreign
stocks (SPY vs EFA) month-to-date, short the dollar for the last 2-5 trading
days of the month, otherwise buy it.

* The signal is there before costs (+4 to +5bp per trade, 52% right), in line
  with the research, but spread and financing take about the same, leaving
  +0.3 to +0.7bp net (t = 0.0-0.2 counting each month once).
* Requiring a bigger stock-market gap, which should strengthen the flow,
  made it worse.
* The dollar did weaken into month-end in 2019-2026 (-5 to -10bp), but not
  before, and it isn't significant once the 7 pairs' shared dollar move is
  counted once per month.

Fails: a real flow, but too small for retail costs.

### CFTC positioning (Commitments of Traders)

`python research/cot.py` tests whether big-trader positioning in CME currency
futures predicts moves, for 9 currencies (EUR, GBP, JPY, CAD, AUD, CHF, NZD,
MXN, ZAR) from 2009 to 2026. Three groups are tested:
speculators (legacy non-commercials), leveraged funds and asset managers.
Positioning is net long / open interest, ranked against the prior 3 years.
Trades enter the Monday after the Friday release and pay spread and carry.

| Rule | Result |
|---|---|
| Fade extreme positioning (top/bottom 10%), hold 4, 8 or 13 weeks | Lost money or flat; no better than random entries |
| Follow extreme positioning | Lost money |
| Follow the 4-week change in positioning, hold 1 or 4 weeks | Lost money |

None of the 24 rule/group/hold combinations was positive in both periods and
better than random entries. The best one, fading leveraged funds for 4
weeks, made +0.11% a trade, about the same as luck (p = 0.07), and was flat
out-of-sample. "The crowd is all-in, so it'll reverse" doesn't work as a
timing rule in this data.

### Three hints from the swing table

`python research/patterns3.py` tests three hints found in 2016-2026 data on
the earlier years they weren't found in, after costs, against shuffled
positions:

* **Stock indices bounce the day after a down day.** This holds before and after
  2016: buying the S&P 500 at the close after a down day made +0.05% a day
  (p = 0.003 vs random days), and Nasdaq +0.06%. The bounce is real, but over
  1997-2026 the strategy made 6.4%/yr (Sharpe 0.44, worst drawdown -36%)
  versus 7.7%/yr (Sharpe 0.40, -57%) for buy-and-hold, at about 250 trades a
  year. It's mostly a lower-exposure way to own the index, and forex.com US
  accounts don't offer indices.
* **Monthly reversal in EUR/JPY, GBP/JPY and EUR/GBP**: lost money before 2016
  and was positive in only 2 of 12 other pairs. It was a fluke of 2016-2026.
* **Monthly momentum in Bitcoin and oil**: not distinguishable from luck
  (p = 0.37 and 0.16).

### How news moves prices

`python research/news.py` uses exact release times (FRED's release calendar
for the US jobs report, CPI and retail sales at 8:30 ET; federalreserve.gov
for Fed decisions at 14:00 ET) and about 2 years of hourly prices (Yahoo's
limit), 91 events. With no forecasts, the release-hour move itself shows which
way the news surprised.

* Size: the release hour moves the dollar 2.8x a normal hour for the jobs
  report, 2.4x for CPI and 6.7x for Fed decisions. Retail sales barely
  registers.
* After the first hour, 2024-2026 shows mild follow-through (all events +14bp
  over 3 days, t = 1.9; Fed decisions +7bp after 4 hours, t = 2.1), but with
  only about 22 events per type.
* Checked on 20 years of daily data (153 Fed decisions, 2007-2026): no
  follow-through at 1, 3 or 5 days (+1.5bp, +0.1bp, -1.4bp). The recent hourly
  result is most likely luck.

So news releases are when big moves happen, but the direction after the first
reaction isn't predictable from price alone. Testing whether the size of the
surprise matters needs historical forecasts (consensus) data.

**News-ahead warning.** `python -m forex_agent.news --hours 48 --pair EUR/USD
--stop 1.1500` lists the jobs report, CPI and Fed decisions in the window,
with the typical first-hour move for each pair in pips (from the study above),
the 2-3x range for a big surprise, and whether that could reach your stop.
It's a risk heads-up, not a trade signal: the scheduled check warns on the run
before each release.

### Data cleaning

Yahoo's FX history contains bad prints, such as USD/NOK at 7.74 for one day in
March 2020 when the real rate was about 11. `data.spike_mask` drops a price
that jumps away from both neighbours and straight back. That applies to live
alerts too, so a bad print can't trigger a false "out of whack" alert. Before
this filter, fading 2-ATR days looked like +114bp a trade; with clean data it
is +3bp and negative out-of-sample.

## Data

* Yahoo Finance chart API: hourly (60 days) and daily (2 years) prices.
* Frankfurter (ECB reference rates): daily-only fallback if Yahoo fails.
* FRED (OECD interest rates, CPI) for carry and value; CFTC public reporting API for positioning research; federalreserve.gov for FOMC dates.

Both are free and need no key. In Claude cloud sessions, the `forex`
environment allows these hosts.

## Customizing

Edit `config.toml`: add or remove pairs, set conversion targets, or tune
thresholds. If you change how often the schedule runs, set
`settings.window_hours` to match.
