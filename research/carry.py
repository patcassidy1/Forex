"""Carry backtest: hold the higher-interest currency of each pair, rebalanced monthly.

    python research/carry.py

Daily return of holding a pair long = price change + (base rate - quote rate)/365
- broker financing markup/365. Rates: OECD 3-month interbank rates from FRED
(monthly), lagged one month so decisions never use rates that weren't known yet.
Positions are sized to equal volatility (10% a year per pair, divided by the
number of pairs). Spread is paid whenever a position changes.
"""

from __future__ import annotations

import csv
import io
import math
import statistics as st
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forex_agent import backtest as bt  # noqa: E402
from forex_agent.data import split_pair  # noqa: E402

FRED_CODE = {"USD": "US", "EUR": "EZ", "GBP": "GB", "JPY": "JP", "CAD": "CA", "AUD": "AU", "CHF": "CH",
             "ZAR": "ZA", "SEK": "SE", "MXN": "MX", "HUF": "HU", "NOK": "NO", "NZD": "NZ"}


def fred_rates(ccy: str) -> dict[tuple[int, int], float]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=IR3TIB01{FRED_CODE[ccy]}M156N"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; forex-agent)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                rows = list(csv.reader(io.StringIO(r.read().decode())))
            break
        except OSError:
            if attempt == 3:
                raise
            import time
            time.sleep(3 * (attempt + 1))
    out = {}
    for d, v in rows[1:]:
        try:
            out[(int(d[:4]), int(d[5:7]))] = float(v) / 100
        except ValueError:
            pass
    return out


def rate_on(series: dict, year: int, month: int, lag: int = 1) -> float | None:
    """Rate known at the start of (year, month): the previous month's average, forward-filled."""
    y, m = year, month - lag
    for _ in range(24):
        while m <= 0:
            y, m = y - 1, m + 12
        if (y, m) in series:
            return series[(y, m)]
        m -= 1
    return None


def load(pairs):
    ccys = sorted({c for p in pairs for c in split_pair(p)})
    rates = {c: fred_rates(c) for c in ccys}  # FRED drops parallel requests; fetch one at a time
    with ThreadPoolExecutor(4) as ex:
        bars = dict(zip(pairs, ex.map(bt.fetch_bars, pairs)))
    return rates, bars


def run(pairs, rates, bars, markup=0.015, threshold=0.01, trend_filter=False, vol_target=0.10):
    common = sorted(set.intersection(*(set(b.dates) for b in bars.values())))
    px = {p: dict(zip(b.dates, b.close)) for p, b in bars.items()}
    pos = {p: 0.0 for p in pairs}
    daily = []  # (date, total, price_part, carry_part)
    month = None
    for k in range(127, len(common)):
        d, dp = common[k], common[k - 1]
        gap_days = (d - dp).days
        tot = price_part = carry_part = 0.0
        for p in pairs:
            if not pos[p]:
                continue
            b, q = split_pair(p)
            rb, rq = rate_on(rates[b], d.year, d.month), rate_on(rates[q], d.year, d.month)
            pr = pos[p] * math.log(px[p][d] / px[p][dp])
            cr = pos[p] * (rb - rq) * gap_days / 365 - abs(pos[p]) * markup * gap_days / 365
            price_part += pr
            carry_part += cr
        tot = price_part + carry_part
        if (d.year, d.month) != month:  # rebalance on the first trading day of each month
            month = (d.year, d.month)
            active = []
            for p in pairs:
                b, q = split_pair(p)
                rb, rq = rate_on(rates[b], d.year, d.month), rate_on(rates[q], d.year, d.month)
                if rb is None or rq is None:
                    continue
                diff = rb - rq
                side = 1 if diff > threshold else -1 if diff < -threshold else 0
                if side and trend_filter:
                    trend = math.log(px[p][dp] / px[p][common[k - 1 - 63]])
                    if trend * side < 0:
                        side = 0  # skip carry trades fighting the 3-month trend
                if side:
                    active.append((p, side))
            new = {p: 0.0 for p in pairs}
            for p, side in active:
                rets = [math.log(px[p][common[j]] / px[p][common[j - 1]]) for j in range(k - 60, k)]
                vol = st.pstdev(rets) * math.sqrt(252) or 1e-9
                new[p] = side * vol_target / vol / max(len(pairs), 1)
            for p in pairs:
                tot -= abs(new[p] - pos[p]) * bt.SPREAD.get(p, 4e-4) / 2
            pos = new
        daily.append((d, tot, price_part, carry_part))
    return daily, pos


def report(daily, cutoff, label):
    def stats(xs):
        r = [x[1] for x in xs]
        ann = st.mean(r) * 252
        vol = st.pstdev(r) * math.sqrt(252)
        eq = pk = dd = 0.0
        for x in r:
            eq += x
            pk = max(pk, eq)
            dd = min(dd, eq - pk)
        return ann, vol, (ann / vol if vol else 0), dd, st.mean(x[2] for x in xs) * 252, st.mean(x[3] for x in xs) * 252
    a, i, o = stats(daily), stats([x for x in daily if x[0] < cutoff]), stats([x for x in daily if x[0] >= cutoff])
    months = {}
    for d, t, *_ in daily:
        months[(d.year, d.month)] = months.get((d.year, d.month), 0) + t
    worst = min(months.items(), key=lambda kv: kv[1])
    print(f"{label:44} {a[0]:+6.1%}/yr  vol {a[1]:5.1%}  Sharpe {a[2]:+.2f}  maxDD {a[3]:+6.1%}  "
          f"[price {a[4]:+.1%} carry {a[5]:+.1%}]  IS Sharpe {i[2]:+.2f}  OOS Sharpe {o[2]:+.2f} ({o[0]:+.1%}/yr)  "
          f"worst month {worst[0][0]}-{worst[0][1]:02d} {worst[1]:+.1%}")


def main():
    pairs = [p.upper() for p in tomllib.load(open(ROOT / "config.toml", "rb"))["trading"]["pairs"]]
    print(f"Carry backtest on {len(pairs)} pairs, monthly rebalance, 10% vol target per pair / {len(pairs)}\n")
    rates, bars = load(pairs)
    cutoff = None
    for markup in (0.0075, 0.015, 0.025):
        for thr in (0.0, 0.01, 0.02):
            for tf in (False, True):
                daily, pos = run(pairs, rates, bars, markup, thr, tf)
                if cutoff is None:
                    cutoff = daily[int(len(daily) * 0.7)][0]
                    print(f"{daily[0][0]} to {daily[-1][0]}, out-of-sample from {cutoff}\n")
                report(daily, cutoff, f"markup {markup:.2%} | min diff {thr:.0%} | trend filter {'on ' if tf else 'off'}")
        print()
    print("Current carry positions (markup 1.5%, min diff 1%, trend filter on):")
    _, pos = run(pairs, rates, bars, 0.015, 0.01, True)
    for p, v in pos.items():
        if v:
            print(f"  {'BUY ' if v > 0 else 'SELL'} {p}")


if __name__ == "__main__":
    main()
