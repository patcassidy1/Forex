"""Fade unusually big weeks: after a pair's 5-day move exceeds K times its
normal 5-day swing (3-year daily standard deviation x sqrt(5)), bet on a
pullback and hold H trading days.

    python research/week_fade.py

Honest caveat: this idea came from looking at 2006-2026 data, so there is no
fully unseen period. The checks are instead: in-sample (first 70% of dates)
vs out-of-sample (last 30%), robustness across neighbouring thresholds and
holding periods, breadth across pairs, and random entries with the same
pairs, counts and holds. One trade per episode (no new trade on a pair within
20 trading days). Costs: forex.com spread plus carry at actual rate gaps
minus a 1.5%/yr markup.
"""

from __future__ import annotations

import datetime as dt
import math
import random
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forex_agent import backtest as bt  # noqa: E402
from forex_agent import carry  # noqa: E402
from forex_agent.data import split_pair  # noqa: E402

PAIRS = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CAD", "AUD/USD", "USD/CHF", "NZD/USD", "EUR/GBP",
         "EUR/JPY", "GBP/JPY", "USD/SEK", "USD/NOK", "USD/MXN", "USD/ZAR", "USD/HUF"]
LOOKBACK = 756   # ~3 years of trading days
GAP = 20         # trading days between trades on one pair
MARKUP = 0.015


class Market:
    def __init__(self):
        with ThreadPoolExecutor(6) as ex:
            self.bars = dict(zip(PAIRS, ex.map(lambda p: bt.fetch_bars(p, "20y"), PAIRS)))
        self.rates, warnings = carry.load_rates(sorted({c for p in PAIRS for c in split_pair(p)}))
        for w in warnings:
            print("warning:", w)
        self.z = {}
        for p, b in self.bars.items():
            c = b.close
            r = [0.0] + [math.log(c[i] / c[i - 1]) for i in range(1, len(c))]
            z = [math.nan] * len(c)
            # rolling 3-year std, updated incrementally
            s1 = sum(r[1:LOOKBACK + 1])
            s2 = sum(x * x for x in r[1:LOOKBACK + 1])
            for i in range(LOOKBACK + 1, len(c)):
                m = s1 / LOOKBACK
                sd = math.sqrt(max(s2 / LOOKBACK - m * m, 1e-12))
                z[i] = math.log(c[i] / c[i - 5]) / (sd * math.sqrt(5))
                s1 += r[i] - r[i - LOOKBACK]
                s2 += r[i] ** 2 - r[i - LOOKBACK] ** 2
            self.z[p] = z
        all_dates = sorted({d for b in self.bars.values() for d in b.dates[LOOKBACK:]})
        self.cutoff = all_dates[int(len(all_dates) * 0.7)]

    def trade(self, p, i, side, hold):
        b = self.bars[p]
        j = i + hold
        if j >= len(b.close):
            return None
        base, quote = split_pair(p)
        d = b.dates[i]
        rb = carry.rate_on(self.rates[base], d.year, d.month)
        rq = carry.rate_on(self.rates[quote], d.year, d.month)
        days = (b.dates[j] - d).days
        carry_part = (side * (rb - rq) - MARKUP) * days / 365 if rb is not None and rq is not None else 0.0
        return side * math.log(b.close[j] / b.close[i]) + carry_part - bt.SPREAD.get(p, bt.DEFAULT_SPREAD)

    def events(self, k, hold):
        out = []
        for p, z in self.z.items():
            last = -10**9
            for i in range(LOOKBACK + 1, len(z) - hold - 1):
                if abs(z[i]) >= k and i - last > GAP:
                    last = i
                    side = -1 if z[i] > 0 else 1      # fade the week's move
                    r = self.trade(p, i, side, hold)
                    if r is not None:
                        out.append((p, i, self.bars[p].dates[i], side, r))
        return out

    def random_p(self, ev, hold, reps=500, seed=5):
        """Share of random-entry runs (same pair counts, side = fade the last 5 days) beating the rule."""
        rng = random.Random(seed)
        actual = st.mean(e[4] for e in ev)
        counts = {}
        for e in ev:
            counts[e[0]] = counts.get(e[0], 0) + 1
        beat = 0
        for _ in range(reps):
            res = []
            for p, n in counts.items():
                c = self.bars[p].close
                for _ in range(n):
                    i = rng.randrange(LOOKBACK + 1, len(c) - hold - 1)
                    side = -1 if c[i] > c[i - 5] else 1
                    res.append(self.trade(p, i, side, hold))
            beat += st.mean(res) >= actual
        return beat / reps


def summ(v):
    if len(v) < 3:
        return f"n={len(v)}"
    m = st.mean(v)
    t = m / (st.pstdev(v) / math.sqrt(len(v)))
    return f"n={len(v):3d} {100 * m:+.2f}% t{t:+.1f} win {sum(x > 0 for x in v) / len(v):.0%}"


def main():
    mk = Market()
    print(f"Out-of-sample from {mk.cutoff}. Net % per trade after spread and carry.\n")
    print("Threshold x hold grid (all data):")
    grid = {}
    for k in (2.5, 3.0, 3.5, 4.0):
        row = []
        for hold in (3, 5, 10, 20):
            ev = mk.events(k, hold)
            grid[(k, hold)] = ev
            row.append(f"{hold:2d}d {100 * st.mean(e[4] for e in ev):+.2f}% (n={len(ev)})")
        print(f"  week >= {k:.1f}x: " + "  ".join(row))

    k, hold = 3.0, 5
    ev = grid[(k, hold)]
    ins = [e[4] for e in ev if e[2] < mk.cutoff]
    oos = [e[4] for e in ev if e[2] >= mk.cutoff]
    print(f"\nMain rule: week >= {k}x, fade, hold {hold} days")
    print(f"  all            {summ([e[4] for e in ev])}")
    print(f"  in-sample      {summ(ins)}")
    print(f"  out-of-sample  {summ(oos)}")
    pos = 0
    per = {}
    for e in ev:
        per.setdefault(e[0], []).append(e[4])
    for p in PAIRS:
        if per.get(p):
            pos += st.mean(per[p]) > 0
    print(f"  positive in {pos}/{len(per)} pairs")
    years = {}
    for e in ev:
        years.setdefault(e[2].year, []).append(e[4])
    print("  by year: " + " ".join(f"{y}:{100 * st.mean(v):+.1f}%({len(v)})" for y, v in sorted(years.items())))
    big = sorted(ev, key=lambda e: e[4])
    print(f"  worst trades: " + ", ".join(f"{e[0]} {e[2]} {100 * e[4]:+.1f}%" for e in big[:3]))
    p_rand = mk.random_p(ev, hold)
    print(f"  random entries beat it in {p_rand:.1%} of 500 runs")
    passes = st.mean(ins) > 0 and st.mean(oos) > 0 and p_rand < 0.05 and pos >= 10
    print(f"\nVERDICT: {'passes' if passes else 'fails'} (needs positive in- and out-of-sample, "
          f"random p < 5%, positive in >= 10 of 15 pairs)")


if __name__ == "__main__":
    main()
