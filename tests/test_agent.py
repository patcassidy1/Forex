import datetime as dt
import math
import unittest

from forex_agent import indicators as ind
from forex_agent.data import PairData
from forex_agent.signals import (
    DEFAULT_TRADING,
    conversion_alerts,
    effective_series,
    trade_plan,
    trading_alerts,
)

H = 3600
START = int(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc).timestamp())


def make_pair(pair, daily_closes, hourly_tail=()):
    """Daily closes on consecutive days, then optional hourly prices on the next day."""
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(len(daily_closes))]
    daily = list(zip(days, daily_closes))
    # One hourly point at the end of each day so price_at works across history.
    hourly = [(START + i * 24 * H + 23 * H, c) for i, c in enumerate(daily_closes)]
    last_day_start = START + len(daily_closes) * 24 * H
    hourly += [(last_day_start + (i + 1) * H, c) for i, c in enumerate(hourly_tail)]
    return PairData(pair, "test", hourly, daily), last_day_start + len(hourly_tail) * H


class IndicatorTests(unittest.TestCase):
    def test_sma_ema(self):
        self.assertEqual(ind.sma([1, 2, 3, 4], 2), 3.5)
        self.assertIsNone(ind.sma([1], 2))
        self.assertAlmostEqual(ind.ema([5] * 30, 10), 5)

    def test_rsi_extremes(self):
        self.assertEqual(ind.rsi(list(range(1, 30))), 100.0)
        self.assertLess(ind.rsi(list(range(30, 1, -1))), 1)
        self.assertIsNone(ind.rsi([1, 2, 3]))

    def test_percentile_and_bollinger(self):
        self.assertEqual(ind.percentile_rank([1, 2, 3, 4], 3), 75.0)
        lo, mid, hi = ind.bollinger([1, 2, 3, 4, 5], 5, 2)
        self.assertEqual(mid, 3)
        self.assertAlmostEqual(hi - mid, 2 * math.sqrt(2.5))


class TradingAlertTests(unittest.TestCase):
    def test_breakout_fires_once(self):
        closes = [1.0 + 0.001 * math.sin(i) for i in range(60)]
        pair, now = make_pair("EUR/USD", closes, hourly_tail=[1.0, 1.0, 1.05, 1.05])
        rules = {a.rule: a for a in trading_alerts(pair, now, 4 * H)}
        self.assertIn("breakout", rules)
        self.assertEqual(rules["breakout"].direction, "bullish")
        # Two hours later with no new extreme, the same breakout is not repeated.
        pair2, now2 = make_pair("EUR/USD", closes, hourly_tail=[1.0, 1.0, 1.05, 1.05, 1.05, 1.05])
        rules2 = {a.rule for a in trading_alerts(pair2, now2, 2 * H)}
        self.assertNotIn("breakout", rules2)

    def test_golden_cross(self):
        p = {**DEFAULT_TRADING, "sma_fast": 5, "sma_slow": 20}
        closes = [1.0 - 0.001 * i for i in range(30)] + [0.97 + 0.004 * i for i in range(6)]
        pair, now = make_pair("EUR/USD", closes, hourly_tail=[1.0])
        crosses = [a for a in trading_alerts(pair, now, 30 * H, p) if a.rule == "sma_cross"]
        self.assertEqual(len(crosses), 1)
        self.assertEqual(crosses[0].direction, "bullish")

    def test_quiet_market_no_alerts(self):
        closes = [1.0 + 0.0005 * math.sin(i / 3) for i in range(250)]
        pair, now = make_pair("EUR/USD", closes, hourly_tail=[closes[-1]] * 4)
        alerts = [a for a in trading_alerts(pair, now, 4 * H) if a.rule not in ("ema_cross",)]
        self.assertEqual(alerts, [])


class ConversionAlertTests(unittest.TestCase):
    cfg = {"have": "USD", "want": "EUR", "lookback_days": 30, "favorable_percentile": 10}

    def test_effective_series_inverts(self):
        self.assertEqual(effective_series("EUR/USD", "USD", "EUR", [2.0]), [0.5])
        self.assertEqual(effective_series("USD/CAD", "USD", "CAD", [1.4]), [1.4])
        with self.assertRaises(ValueError):
            effective_series("GBP/JPY", "USD", "EUR", [1])

    def test_best_rate_when_eurusd_drops(self):
        closes = [1.10 + 0.002 * math.sin(i) for i in range(40)]
        # EUR/USD falls -> each USD buys more EUR -> favorable.
        pair, now = make_pair("EUR/USD", closes, hourly_tail=[1.10, 1.10, 1.07])
        alerts = conversion_alerts(pair, self.cfg, now, 4 * H)
        self.assertEqual([a.rule for a in alerts], ["range"])
        self.assertEqual(alerts[0].strength, 3)

    def test_target(self):
        closes = [1.10] * 40
        cfg = {**self.cfg, "target": 0.93}
        pair, now = make_pair("EUR/USD", closes, hourly_tail=[1.10, 1.07])  # 1/1.07 = 0.9346
        self.assertIn("target", [a.rule for a in conversion_alerts(pair, cfg, now, 4 * H)])
        pair, now = make_pair("EUR/USD", closes, hourly_tail=[1.10, 1.09])
        self.assertNotIn("target", [a.rule for a in conversion_alerts(pair, cfg, now, 4 * H)])


class TradePlanTests(unittest.TestCase):
    def test_buy_plan_levels(self):
        plan = trade_plan("EUR/USD", "bullish", 1.1000, 0.0080)
        self.assertEqual(plan["side"], "buy")
        self.assertAlmostEqual(plan["stop"], 1.0880)
        self.assertAlmostEqual(plan["target"], 1.1240)
        self.assertEqual((plan["stop_pips"], plan["target_pips"]), (120, 240))

    def test_sell_plan_jpy_pips(self):
        plan = trade_plan("USD/JPY", "bearish", 150.0, 1.0)
        self.assertEqual(plan["side"], "sell")
        self.assertGreater(plan["stop"], 150.0)
        self.assertEqual(plan["stop_pips"], 150)

    def test_position_sizing(self):
        cfg = {"account_size": 10_000, "risk_percent": 1.0}
        # EUR/USD: 120-pip stop, $100 risk -> 100 / 0.012 = 8,333 -> 8,000 units.
        plan = trade_plan("EUR/USD", "bullish", 1.1, 0.008, cfg)
        self.assertEqual(plan["units"], 8000)
        # EUR/JPY: loss is in JPY, converted through USD/JPY.
        plan = trade_plan("EUR/JPY", "bullish", 160.0, 1.0, cfg, {"USD/JPY": 150.0})
        # stop 1.5 JPY/unit = 0.01 USD/unit -> 10,000 units
        self.assertEqual(plan["units"], 10000)
        # No conversion rate available -> no size suggested.
        self.assertNotIn("units", trade_plan("EUR/JPY", "bullish", 160.0, 1.0, cfg, {}))

    def test_atr_uses_ranges(self):
        pair, now = make_pair("EUR/USD", [1.0] * 20)
        pair.ranges = {d: (1.01, 0.99) for d, _ in pair.daily}
        self.assertAlmostEqual(pair.atr(now, 14), 0.02)


class PipSizeTest(unittest.TestCase):
    def test_pip_sizes(self):
        from forex_agent.signals import pip_size
        self.assertEqual(pip_size("EUR/USD"), 0.0001)
        self.assertEqual(pip_size("USD/JPY"), 0.01)
        self.assertEqual(pip_size("USD/HUF"), 0.01)
        self.assertEqual(pip_size("USD/SEK"), 0.0001)


class BigWeekTest(unittest.TestCase):
    def test_week_z(self):
        import math, random
        from forex_agent.signals import week_z
        rng = random.Random(1)
        px = [1.0]
        for _ in range(800):
            px.append(px[-1] * math.exp(rng.gauss(0, 0.005)))
        self.assertLess(abs(week_z(px)), 3)
        jumped = px[:-1] + [px[-6] * math.exp(0.005 * math.sqrt(5) * 4)]
        self.assertGreater(week_z(jumped), 3)
        self.assertIsNone(week_z(px[:100]))


class PositionHelpersTest(unittest.TestCase):
    def test_trading_days_and_pnl(self):
        import datetime as dt
        from forex_agent.position import add_trading_days, trading_days_between, usd_pnl
        fri = dt.date(2026, 12, 4)
        self.assertEqual(add_trading_days(fri, 1), dt.date(2026, 12, 7))
        self.assertEqual(trading_days_between(fri, dt.date(2026, 12, 7)), 1)
        self.assertAlmostEqual(usd_pnl("GBP/USD", 10000, 0.0105, 1.29), 105.0)
        self.assertAlmostEqual(usd_pnl("USD/JPY", 10000, 1.0, 160.0), 62.5)
        self.assertIsNone(usd_pnl("EUR/GBP", 10000, 0.001, 0.83))


class NewsCalendarTest(unittest.TestCase):
    def test_fomc_and_fred_parsing(self):
        from forex_agent import news
        pages = {
            "fomc": "2026 FOMC Meetings January 27-28 Jan/Feb 31-1 March 17-18* "
                    "December 8-9 2027 FOMC Meetings January 26-27 ",
            "fred": "Employment Situation Friday, December 4, 2026 Friday, January 8, 2027",
        }
        orig = news._get
        news._get = lambda url: pages["fomc" if "federalreserve" in url else "fred"]
        try:
            d = dt.date
            self.assertEqual(news.fomc_dates(d(2026, 1, 1), d(2026, 12, 31)),
                             [d(2026, 1, 28), d(2026, 2, 1), d(2026, 3, 18), d(2026, 12, 9)])
            self.assertEqual(news.fred_dates(50, d(2026, 12, 1), d(2026, 12, 31)), [d(2026, 12, 4)])
            now = dt.datetime(2026, 12, 3, 12, tzinfo=dt.timezone.utc)
            ev, err = news.upcoming(48, now)
            self.assertEqual(err, [])
            # jobs report and CPI pages both return Dec 4 here; Fed Dec 9 is outside 48h
            self.assertEqual([e[0] for e in ev][0], dt.datetime(2026, 12, 4, 13, 30, tzinfo=dt.timezone.utc))
            self.assertNotIn("Fed rate decision", [e[1] for e in ev])
        finally:
            news._get = orig


class FixedRiskSizingTest(unittest.TestCase):
    def test_usd_quote_and_base(self):
        # GBP/USD, 2x ATR of 0.0080 -> 160-pip stop; $50 / $0.016 per unit = 3,125 -> 3,000 units
        p = trade_plan("GBP/USD", "bullish", 1.30, 0.0080, {"stop_atr": 2.0, "risk_amount": 50})
        self.assertEqual(p["units"], 3000)
        self.assertAlmostEqual(p["min_lot_risk"], 16.0)
        # USD/JPY at 150, stop 3 yen -> $0.02 per unit -> 2,000 units
        p = trade_plan("USD/JPY", "bearish", 150.0, 1.5, {"stop_atr": 2.0, "risk_amount": 50}, {"USD/JPY": 150.0})
        self.assertEqual(p["units"], 2000)

    def test_too_wide(self):
        p = trade_plan("GBP/USD", "bullish", 1.30, 0.04, {"stop_atr": 2.0, "risk_amount": 50})
        self.assertEqual(p["units"], 0)
        self.assertAlmostEqual(p["min_lot_risk"], 80.0)


class JournalTest(unittest.TestCase):
    def test_trade_stop_and_time_exit(self):
        from forex_agent import journal
        from forex_agent.backtest import Bars
        d = [dt.date(2026, 1, 1) + dt.timedelta(days=k) for k in range(8)]
        # sell signal at i=0 (z>0): stop above entry; day 2 high touches it
        b = Bars("EUR/USD", d, [1.0] * 8, [1.0, 1.0, 1.03, 1.0, 1.0, 1.0, 1.0, 1.0], [0.99] * 8,
                 [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.98, 1.0])
        side, entry, stop, j, px, status = journal.trade(b, 0, 3.5, 0.01)
        self.assertEqual((side, stop, j, status), (-1, 1.02, 2, "stopped"))
        b.high[2] = 1.0
        side, entry, stop, j, px, status = journal.trade(b, 0, 3.5, 0.01)
        self.assertEqual((j, px, status), (5, 1.0, "closed"))


class ReviewTest(unittest.TestCase):
    def test_adds_to_losers(self):
        from forex_agent.review import adds_to_losers
        t = lambda side, day, price, close=None: dict(pair="USD/MXN", side=side, open=dt.datetime(2026, 11, day),
                                                      close=close, open_price=price)
        a = t("sell", 2, 19.40)
        b = t("sell", 10, 19.70)                                  # sold higher while 19.40 open: adding to a loser
        c = t("sell", 12, 19.20)                                  # sold lower: adding to a winner, not flagged
        d = t("sell", 1, 18.50, close=dt.datetime(2026, 11, 1, 5))  # closed before the others opened
        self.assertEqual([x[1]["open_price"] for x in adds_to_losers([a, b, c, d])], [19.70])

    def test_trading_days(self):
        from forex_agent.review import trading_days
        self.assertEqual(trading_days(dt.datetime(2026, 12, 4), dt.datetime(2026, 12, 7)), 1)  # Fri -> Mon


if __name__ == "__main__":
    unittest.main()


class BacktestTests(unittest.TestCase):
    def _bars(self, highs, lows, closes):
        from forex_agent.backtest import Bars
        d = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(len(closes))]
        return Bars("EUR/USD", d, list(closes), list(highs), list(lows), list(closes))

    def test_stop_hit_before_target_same_day(self):
        from forex_agent import backtest as bt
        n = 205
        closes = [1.0] * n
        b = self._bars([1.0] * (n - 1) + [1.10], [1.0] * (n - 1) + [0.90], closes)
        ind = {"atr": [0.01] * n}
        bt.STRATEGIES["_t"] = (lambda b, ind, i: 1 if i == 203 else 0, 1.5, 2.0, 10)
        try:
            (t,) = bt.simulate(b, ind, "_t")
        finally:
            del bt.STRATEGIES["_t"]
        self.assertEqual(t.reason, "stop")
        self.assertLess(t.r, -1.0)  # full stop-out plus costs

    def test_passes_requires_both_periods(self):
        from forex_agent.backtest import passes
        good = {"trades": 30, "expectancy_r": 0.2, "profit_factor": 1.5}
        bad = {"trades": 30, "expectancy_r": -0.1, "profit_factor": 0.8}
        self.assertTrue(passes(good, good))
        self.assertFalse(passes(good, bad))


class StretchTests(unittest.TestCase):
    def test_stretch_levels(self):
        from forex_agent.signals import DEFAULT_TRADING, stretch_state
        daily = [1.0] * 49 + [1.05]
        avg = sum(daily) / 50
        self.assertEqual(stretch_state(daily, (1.05 - avg) / 4.2, DEFAULT_TRADING)[0], "extreme_high")
        self.assertEqual(stretch_state(daily, (1.05 - avg) / 3.7, DEFAULT_TRADING)[0], "high")
        self.assertIsNone(stretch_state(daily, (1.05 - avg) / 2.0, DEFAULT_TRADING)[0])
        low = [1.0] * 49 + [0.95]
        self.assertEqual(stretch_state(low, (sum(low) / 50 - 0.95) / 4.5, DEFAULT_TRADING)[0], "extreme_low")
