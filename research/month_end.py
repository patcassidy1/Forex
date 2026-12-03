"""Month-end dollar flows: does the dollar move predictably into month-end?

    python research/month_end.py

Background (Melvin & Prins 2015 and later work): foreign investors who own
hedged US stocks rebalance their currency hedges at the month-end 4pm London
fix. If US stocks beat foreign stocks during the month, they have to sell
more dollars forward, so the dollar tends to weaken into month-end, and the
other way round.

Tests, on 7 major USD pairs, 2006-2026, daily closes:
  A) Unconditional: dollar direction over the last N trading days of the month,
     and over the first 2 days of the next month (unwind).
  B) Hedge-rebalancing signal: month-to-date S&P 500 (SPY) minus developed
     ex-US stocks (EFA, in USD) up to the entry day. US stocks ahead -> short
     the dollar into month-end; behind -> long the dollar.
Costs: forex.com spread per trade plus carry (rate gap minus 1.5%/yr markup).
Checks: in-sample (to Oct 2019) vs out-of-sample, per-pair breadth, a
minimum-gap filter on the signal, and t-stats per month (the 7 pairs share
the same dollar move, so per-trade t-stats overstate the evidence).
"""

from __future__ import annotations

import datetime as dt
import math
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forex_agent import backtest as bt, carry  # noqa: E402
from forex_agent.data import _yahoo_chart, split_pair  # noqa: E402

MAJORS = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CAD", "AUD/USD", "USD/CHF", "NZD/USD"]
MARKUP = 0.015
CUTOFF = dt.date(2019, 10, 1)   # about 70/30 split of 2006-2026


def equity(sym):
    r = _yahoo_chart(sym, "20y", "1d")
    out = {}
    for t, c in zip(r["timestamp"], r["indicators"]["quote"][0]["close"]):
        if c:
            out[dt.datetime.fromtimestamp(t, dt.timezone.utc).date()] = c
    return out


def last_on_or_before(series: dict, dates: list, d: dt.date):
    # dates sorted
    lo, hi = 0, len(dates) - 1
    if d < dates[0]:
        return None
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if dates[mid] <= d:
            lo = mid
        else:
            hi = mid - 1
    return series[dates[lo]]


def usd_sign(pair):
    return 1 if split_pair(pair)[0] == "USD" else -1


def main():
    with ThreadPoolExecutor(6) as ex:
        bars = dict(zip(MAJORS, ex.map(lambda p: bt.fetch_bars(p, "20y"), MAJORS)))
        spy, efa = ex.map(equity, ["SPY", "EFA"])
    rates, _ = carry.load_rates(sorted({c for p in MAJORS for c in split_pair(p)}))
    sd, ed = sorted(spy), sorted(efa)

    def trade_usd(p, i, j, usd_dir):
        """Net return of being long (usd_dir=+1) or short (-1) the dollar from close i to close j."""
        b = bars[p]
        side = usd_dir * usd_sign(p)            # +1 = buy the pair
        base, quote = split_pair(p)
        d = b.dates[i]
        rb, rq = carry.rate_on(rates[base], d.year, d.month), carry.rate_on(rates[quote], d.year, d.month)
        days = (b.dates[j] - d).days
        c = (side * (rb - rq) - MARKUP) * days / 365 if rb is not None and rq is not None else 0.0
        return side * math.log(b.close[j] / b.close[i]) + c - bt.SPREAD.get(p, bt.DEFAULT_SPREAD)

    def gross_usd(p, i, j):
        b = bars[p]
        return usd_sign(p) * math.log(b.close[j] / b.close[i])

    # month-end indices per pair: last trading day of each month
    ends = {}
    for p, b in bars.items():
        e = []
        for i in range(1, len(b.dates) - 3):
            if b.dates[i].month != b.dates[i + 1].month:
                e.append(i)
        ends[p] = e

    def summ(v):
        if len(v) < 3:
            return f"n={len(v)}"
        m = st.mean(v)
        t = m / (st.pstdev(v) / math.sqrt(len(v))) if st.pstdev(v) else 0
        return f"n={len(v):4d} {m * 1e4:+6.1f}bp t{t:+.1f} win {sum(x > 0 for x in v) / len(v):.0%}"

    print("A) Unconditional dollar move (before costs), average over 7 majors")
    for label, a, bb in [("last 5 days -> month-end", -5, 0), ("last 3 days -> month-end", -3, 0),
                         ("last day only", -1, 0), ("month-end -> 2nd day of next month", 0, 2)]:
        v, ins, oos = [], [], []
        for p in MAJORS:
            for i in ends[p]:
                if i + a < 1 or i + bb >= len(bars[p].close):
                    continue
                r = gross_usd(p, i + a, i + bb)
                v.append(r)
                (ins if bars[p].dates[i] < CUTOFF else oos).append(r)
        print(f"   {label:36s} {summ(v)} | in {summ(ins)} | out {summ(oos)}")
        bym = {}
        for p in MAJORS:
            for i in ends[p]:
                if i + a >= 1 and i + bb < len(bars[p].close):
                    bym.setdefault((bars[p].dates[i].year, bars[p].dates[i].month), []).append(gross_usd(p, i + a, i + bb))
        mv = [st.mean(x) for x in bym.values()]
        mo = [st.mean(x) for k, x in bym.items() if dt.date(k[0], k[1], 1) >= CUTOFF]
        print(f"   {'':36s} per month: {summ(mv)} | out-of-sample months {summ(mo)}")

    print("\nB) Hedge-rebalancing signal: US stocks beat foreign month-to-date -> short USD into month-end")
    for k in (5, 3, 2):
        for min_gap in (0.0, 0.02):
            rows = []
            for p in MAJORS:
                b = bars[p]
                for i in ends[p]:
                    e = i - k
                    if e < 25:
                        continue
                    # month start = last close of the previous month
                    m0 = max(x for x in ends[p] if x < i) if any(x < i for x in ends[p]) else None
                    if m0 is None:
                        continue
                    d0, d1 = b.dates[m0], b.dates[e]
                    vals = [last_on_or_before(spy, sd, d0), last_on_or_before(spy, sd, d1),
                            last_on_or_before(efa, ed, d0), last_on_or_before(efa, ed, d1)]
                    if None in vals:
                        continue
                    gap = math.log(vals[1] / vals[0]) - math.log(vals[3] / vals[2])
                    if abs(gap) < min_gap:
                        continue
                    usd_dir = -1 if gap > 0 else 1
                    rows.append((p, b.dates[i], trade_usd(p, e, i, usd_dir), gross_usd(p, e, i) * usd_dir, e, i))
            net = [r[2] for r in rows]
            gross = [r[3] for r in rows]
            ins = [r[2] for r in rows if r[1] < CUTOFF]
            oos = [r[2] for r in rows if r[1] >= CUTOFF]
            per = {}
            for r in rows:
                per.setdefault(r[0], []).append(r[2])
            pos = sum(st.mean(v) > 0 for v in per.values())
            print(f"   enter {k}d before, gap >= {min_gap:.0%}: gross {summ(gross)}")
            print(f"      net  {summ(net)} | in-sample {summ(ins)} | out-of-sample {summ(oos)}")
            bym = {}
            for r in rows:
                bym.setdefault((r[1].year, r[1].month), []).append(r[2])
            mv = [st.mean(v) for v in bym.values()]
            print(f"      positive in {pos}/7 pairs | per month (pairs averaged): {summ(mv)}")

    print(f"\n   Costs: about {st.mean(bt.SPREAD[p] for p in MAJORS) * 1e4:.1f}bp spread per trade, plus overnight "
          "financing (gross minus net above shows the total).")


if __name__ == "__main__":
    main()
