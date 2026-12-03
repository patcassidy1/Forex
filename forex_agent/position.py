"""Watch an open position: distance to stop/target, P&L, and time limit.

    python -m forex_agent.position --pair GBP/USD --side buy --units 10000 \\
        --entry 1.2965 --stop 1.2860 --target 1.3250 --opened 2026-12-03 --max-days 20

Position details are passed on the command line (e.g. from the scheduled
task's prompt), so nothing about your account is stored in this repository.
The first line is a status word: OK, NEAR STOP, NEAR TARGET, STOP HIT?,
TARGET HIT?, TIME LIMIT SOON or TIME LIMIT REACHED. Hits are inferred from
hourly closes and Yahoo mid prices; check the app for the real fill.
"""

from __future__ import annotations

import argparse
import datetime as dt

from .data import fetch_pair, split_pair
from .signals import pip_size


def trading_days_between(a: dt.date, b: dt.date) -> int:
    days, d = 0, a
    while d < b:
        d += dt.timedelta(days=1)
        if d.weekday() < 5:
            days += 1
    return days


def add_trading_days(a: dt.date, n: int) -> dt.date:
    d = a
    while n > 0:
        d += dt.timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def usd_pnl(pair: str, units: float, move: float, price: float) -> float | None:
    """P&L in USD for a price move of `move` (quote currency per unit of base)."""
    base, quote = split_pair(pair)
    if quote == "USD":
        return units * move
    if base == "USD":
        return units * move / price
    return None  # cross pair: no USD conversion available here


def check(pair, side, units, entry, stop, target, opened, max_days, now=None):
    d = fetch_pair(pair)
    now_ts = int((now or dt.datetime.now(dt.timezone.utc)).timestamp())
    price = d.price_at(now_ts)
    sign = 1 if side == "buy" else -1
    atr = d.atr(now_ts) or abs(entry - stop)
    pip = pip_size(pair)
    opened_ts = int(dt.datetime.combine(opened, dt.time(0), dt.timezone.utc).timestamp())
    since = [c for t, c in d.hourly if opened_ts <= t <= now_ts] or [price]
    worst = min(since) if side == "buy" else max(since)
    best = max(since) if side == "buy" else min(since)

    to_stop = (price - stop) * sign            # > 0 while above (buy) / below (sell) the stop
    to_target = (target - price) * sign if target else None
    today = dt.datetime.fromtimestamp(now_ts, dt.timezone.utc).date()
    day_n = trading_days_between(opened, today)
    exit_by = add_trading_days(opened, max_days)

    if (worst - stop) * sign <= 0:
        status = "STOP HIT?"
    elif target and (target - best) * sign <= 0:
        status = "TARGET HIT?"
    elif day_n >= max_days:
        status = "TIME LIMIT REACHED"
    elif to_stop <= 0.5 * atr:
        status = "NEAR STOP"
    elif to_target is not None and to_target <= 0.5 * atr:
        status = "NEAR TARGET"
    elif max_days - day_n <= 2:
        status = "TIME LIMIT SOON"
    else:
        status = "OK"

    pnl = usd_pnl(pair, units, (price - entry) * sign, price)
    digits = 3 if pip == 0.01 else 5
    f = lambda v: f"{v:.{digits}f}"
    lines = [
        status,
        f"{pair} {side.upper()} {units:,.0f} @ {f(entry)} | now {f(price)} | "
        + (f"P&L {'+' if pnl >= 0 else '-'}${abs(pnl):,.0f} " if pnl is not None else "")
        + f"({(price - entry) * sign / pip:+.0f} pips)",
        f"stop {f(stop)}: {to_stop / pip:.0f} pips away ({to_stop / atr:.1f}x daily range)"
        + (f" | target {f(target)}: {to_target / pip:.0f} pips away" if target else ""),
        f"day {day_n} of {max_days} (time exit by {exit_by})",
    ]
    return status, "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forex_agent.position", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--side", required=True, choices=["buy", "sell"])
    ap.add_argument("--units", type=float, required=True)
    ap.add_argument("--entry", type=float, required=True)
    ap.add_argument("--stop", type=float, required=True)
    ap.add_argument("--target", type=float)
    ap.add_argument("--opened", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--max-days", type=int, default=20)
    a = ap.parse_args(argv)
    _, text = check(a.pair.upper(), a.side, a.units, a.entry, a.stop, a.target, a.opened, a.max_days)
    print(text)


if __name__ == "__main__":
    main()
