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

## Data

* Yahoo Finance chart API: hourly (60 days) and daily (2 years) prices.
* Frankfurter (ECB reference rates): daily-only fallback if Yahoo fails.

Both are free and need no key. In Claude cloud sessions, the `forex`
environment allows these hosts.

## Customizing

Edit `config.toml`: add or remove pairs, set conversion targets, or tune
thresholds. If you change how often the schedule runs, set
`settings.window_hours` to match.
