"""Band trigger: buy when price is K standard deviations below its 6-month
average, sell when K above; exit when it gets back to the average, or after
MAXH trading days. Optional "steady" filter: only trade when the previous 6
months were range-bound (small drift relative to the spread around the mean).

    python research/mean_band.py

Same costs and checks as week_fade.py: forex.com spread, carry at actual rate
gaps minus a 1.5%/yr markup, in/out-of-sample split (70/30), random entries,
breadth across pairs, one trade at a time per pair.
"""
from __future__ import annotations

import math
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from week_fade import Market, MARKUP, summ  # noqa: E402
from forex_agent import backtest as bt, carry  # noqa: E402
from forex_agent.data import split_pair  # noqa: E402

N = 126       # 6 months of trading days
MAXH = 40


def cost(mk, p, i, j, side):
    b = mk.bars[p]
    base, quote = split_pair(p)
    d = b.dates[i]
    rb = carry.rate_on(mk.rates[base], d.year, d.month)
    rq = carry.rate_on(mk.rates[quote], d.year, d.month)
    days = (b.dates[j] - d).days
    c = (side * (rb - rq) - MARKUP) * days / 365 if rb is not None and rq is not None else 0.0
    return c - bt.SPREAD.get(p, bt.DEFAULT_SPREAD)


_STATS = {}


def stats(mk, p):
    """Rolling 6-month mean and sd of log price (window ends the day before i), and 6-month drift."""
    if p not in _STATS:
        L = [math.log(x) for x in mk.bars[p].close]
        M, S, D = [0.0] * len(L), [0.0] * len(L), [0.0] * len(L)
        s1 = sum(L[:N]); s2 = sum(x * x for x in L[:N])
        for i in range(N, len(L)):
            m = s1 / N
            M[i], S[i] = m, math.sqrt(max(s2 / N - m * m, 1e-14))
            D[i] = abs(L[i - 1] - L[i - N])
            s1 += L[i] - L[i - N]; s2 += L[i] ** 2 - L[i - N] ** 2
        _STATS[p] = (L, M, S, D)
    return _STATS[p]


def run(mk, k, steady=None, stop=None, rng=None):
    out = []
    for p, b in mk.bars.items():
        c = b.close
        L, M, S, D = stats(mk, p)
        i = N + 800
        while i < len(c) - MAXH - 1:
            m, sd = M[i], S[i]
            z = (L[i] - m) / sd
            ok = abs(z) >= k
            if ok and steady is not None:
                ok = D[i] / sd <= steady             # how trending the last 6 months were
            if rng is not None:                       # random baseline: random days, same exit rule
                ok = rng.random() < rng.rate
            if not ok:
                i += 1
                continue
            side = -1 if z > 0 else 1
            target = m
            j = i + 1
            while j < i + MAXH and (L[j] - target) * side < 0:
                if stop and (L[j] - m) / sd * side < -(abs(z) + stop):
                    break
                j += 1
            r = side * math.log(c[j] / c[i]) + cost(mk, p, i, j, side)
            out.append((p, b.dates[i], r, j - i))
            i = j + 1
    return out


def report(mk, label, ev, rate_days):
    if not ev:
        print(f"{label}: no trades"); return
    ins = [e[2] for e in ev if e[1] < mk.cutoff]
    oos = [e[2] for e in ev if e[1] >= mk.cutoff]
    per = {}
    for e in ev:
        per.setdefault(e[0], []).append(e[2])
    pos = sum(st.mean(v) > 0 for v in per.values())
    # random baseline: enter on random days at the same rate, same exit rule (back to mean)
    beat = 0
    actual = st.mean(e[2] for e in ev)
    for s in range(200):
        r = random.Random(s)
        r.rate = len(ev) / rate_days
        rv = run(mk, 0, rng=r)
        beat += st.mean(x[2] for x in rv) >= actual
    print(f"{label}\n   all {summ([e[2] for e in ev])} | avg hold {st.mean(e[3] for e in ev):.0f}d"
          f"\n   in-sample {summ(ins)}\n   out-of-sample {summ(oos)}"
          f"\n   positive in {pos}/{len(per)} pairs | random entries beat it {beat / 2:.0f}% of 200 runs")


def main():
    mk = Market()
    days = sum(len(b.close) - N - 800 - MAXH for b in mk.bars.values())
    print(f"Out-of-sample from {mk.cutoff}. Net % per trade after spread and carry.\n")
    for k in (1.5, 2.0, 2.5):
        report(mk, f"K={k}: all conditions", run(mk, k), days)
        report(mk, f"K={k}: steady 6 months only (drift <= 1 sd)", run(mk, k, steady=1.0), days)
        print()


if __name__ == "__main__":
    main()
