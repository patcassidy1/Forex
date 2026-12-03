"""Paper-trade log for the big-week fade, rebuilt from price history.

    python -m forex_agent.journal --since 2026-01-01 --risk-usd 100

Every big-week signal since --since is "taken" exactly by the rules: entry at
that day's close, stop 2x the daily ATR, close after 5 trading days (or at the
stop if a daily high/low touched it), sized to lose about --risk-usd at the
stop in 1,000-unit steps. Signals where even 1,000 units risks more than
1.5x --risk-usd are listed as skipped. Nothing is stored: the log is
recomputed each run, so it always matches the rules. The live alert can fire
a few hours before or after the daily close, so your real fills will differ.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import backtest as bt
from .data import split_pair
from .signals import DEFAULT_TRADING, pip_size, week_z

HOLD = 5
STOP_ATR = 2.0
LOOKBACK = 756


def usd_per_quote(quote: str, d: dt.date, closes: dict[str, dict[dt.date, float]]) -> float | None:
    """USD value of 1 unit of `quote` currency on date d (last close on or before d)."""
    if quote == "USD":
        return 1.0

    def last(pair):
        series = closes.get(pair) or {}
        days = [x for x in series if x <= d]
        return series[max(days)] if days else None

    if (p := last(f"{quote}/USD")):
        return p
    if (p := last(f"USD/{quote}")):
        return 1 / p
    return None


def signals(b: bt.Bars, since: dt.date, z_level: float):
    c = b.close
    atr = bt.atr_s(b.high, b.low, b.close, 14)
    prev = None
    for i in range(LOOKBACK + 7, len(c)):
        z = week_z(c[: i + 1], LOOKBACK)
        if b.dates[i] >= since and z is not None and abs(z) >= z_level and not (
                prev is not None and abs(prev) >= z_level and prev * z > 0) and atr[i]:
            yield i, z, atr[i]
        prev = z


def trade(b: bt.Bars, i: int, z: float, atr: float):
    side = -1 if z > 0 else 1
    entry = b.close[i]
    stop = entry - side * STOP_ATR * atr
    last = min(i + HOLD, len(b.close) - 1)
    for j in range(i + 1, last + 1):
        if (side == 1 and b.low[j] <= stop) or (side == -1 and b.high[j] >= stop):
            return side, entry, stop, j, stop, "stopped"
    return side, entry, stop, last, b.close[last], "closed" if i + HOLD <= len(b.close) - 1 else "open"


def build(pairs: list[str], since: dt.date, risk: float, z_level: float):
    need = sorted(set(pairs) | {f"{q}/USD" if q in ("EUR", "GBP", "AUD", "NZD") else f"USD/{q}"
                                for p in pairs for q in split_pair(p) if q != "USD"})
    with ThreadPoolExecutor(6) as ex:
        bars = dict(zip(need, ex.map(lambda p: bt.fetch_bars(p, "5y"), need)))
    closes = {p: dict(zip(b.dates, b.close)) for p, b in bars.items()}
    rows = []
    for p in pairs:
        b = bars[p]
        quote = split_pair(p)[1]
        for i, z, atr in signals(b, since, z_level):
            side, entry, stop, j, exit_px, status = trade(b, i, z, atr)
            conv = usd_per_quote(quote, b.dates[i], closes)
            if not conv:
                continue
            loss_per_unit = abs(entry - stop) * conv
            units = int(risk / loss_per_unit // 1000 * 1000)
            row = dict(pair=p, date=b.dates[i], z=z, side="buy" if side == 1 else "sell", entry=entry,
                       stop=stop, exit_date=b.dates[j], exit=exit_px, status=status, units=units,
                       min_risk=1000 * loss_per_unit)
            if units == 0:
                if row["min_risk"] <= 1.5 * risk:
                    row["units"] = 1000
                else:
                    row["status"] = "skipped"
            row["usd"] = (row["units"] * side * (exit_px - entry)
                          * (usd_per_quote(quote, b.dates[j], closes) or conv)) if row["status"] != "skipped" else 0.0
            row["pips"] = side * (exit_px - entry) / pip_size(p)
            rows.append(row)
    return sorted(rows, key=lambda r: (r["date"], r["pair"]))


def render(rows, since, risk) -> str:
    out = [f"BIG-WEEK PAPER LOG since {since} (${risk:,.0f} risk per trade)"]
    if not rows:
        out.append("No big-week signals yet.")
        return "\n".join(out)
    for r in rows:
        dg = 3 if pip_size(r["pair"]) == 0.01 else 5
        f = lambda v: f"{v:.{dg}f}"
        if r["status"] == "skipped":
            out.append(f"{r['date']} {r['pair']} {r['side'].upper()} ({r['z']:+.1f}x): skipped, "
                       f"1,000 units would risk ${r['min_risk']:,.0f}")
            continue
        verb = {"open": "open, now", "stopped": "stopped at", "closed": "closed at"}[r["status"]]
        out.append(f"{r['date']} {r['pair']} {r['side'].upper()} {r['units']:,} @ {f(r['entry'])} "
                   f"(stop {f(r['stop'])}) -> {verb} {f(r['exit'])} {r['exit_date']}: "
                   f"{r['pips']:+.0f} pips, {'+' if r['usd'] >= 0 else '-'}${abs(r['usd']):,.0f}")
    done = [r for r in rows if r["status"] in ("closed", "stopped")]
    opn = [r for r in rows if r["status"] == "open"]
    if done:
        tot = sum(r["usd"] for r in done)
        wins = sum(r["usd"] > 0 for r in done)
        out.append(f"Closed: {len(done)} trades, {wins} won, total {'+' if tot >= 0 else '-'}${abs(tot):,.0f} "
                   f"({tot / risk:+.1f}R). Judge it after about 30 trades.")
    if opn:
        o = sum(r["usd"] for r in opn)
        out.append(f"Open: {len(opn)}, marked at {'+' if o >= 0 else '-'}${abs(o):,.0f}")
    return "\n".join(out)


def main(argv=None):
    from .__main__ import load_config
    ap = argparse.ArgumentParser(prog="forex_agent.journal", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--risk-usd", type=float, required=True)
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.toml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    z = {**DEFAULT_TRADING, **cfg.get("trading", {}).get("params", {})}["big_week_z"]
    print(render(build(cfg["trading"]["pairs"], a.since, a.risk_usd, z), a.since, a.risk_usd))


if __name__ == "__main__":
    main()
