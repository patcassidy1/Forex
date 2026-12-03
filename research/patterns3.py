"""Test three hints from the swing-predictability table (research note, Dec 2026).

    python research/patterns3.py

The hints were spotted in 2016-2026 data, so that period is "seen". The real
test is the earlier, unseen period. Each rule is also compared with the same
positions shuffled across random days/months (same mix of long/short/flat),
so a market that simply went up doesn't count as a pattern.

1. Stock-index next-day reversal (S&P 500, Nasdaq 100): buy at the close after
   a down day, sell at the next close. Cost 0.02% round trip (index futures or
   ETF; forex.com US accounts don't offer indices).
2. Monthly reversal in currency crosses (EUR/JPY, GBP/JPY, EUR/GBP, plus all
   other pairs as a check on cherry-picking): at each month-end bet against
   the month's move, hold one month. forex.com spread + carry (rate gap minus
   1.5%/yr markup).
3. Monthly momentum in Bitcoin and crude oil: at each month-end bet with the
   month's move, hold one month. Cost 0.2% (BTC) / 0.05% (oil) round trip.
   Oil uses Yahoo's continuous front-month future, which includes roll jumps.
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
from forex_agent.data import _yahoo_chart, split_pair  # noqa: E402

SEEN_FROM = dt.date(2016, 12, 1)   # the table that suggested these used 2016-12 onward
RECENT_FROM = dt.date(2023, 1, 1)
MARKUP = 0.015
FX_PAIRS = ["EUR/JPY", "GBP/JPY", "EUR/GBP", "EUR/USD", "GBP/USD", "USD/JPY", "USD/CAD", "AUD/USD",
            "USD/CHF", "NZD/USD", "USD/SEK", "USD/NOK", "USD/MXN", "USD/ZAR", "USD/HUF"]
HINT_FX = FX_PAIRS[:3]


def closes(symbol: str, range_: str = "30y") -> list[tuple[dt.date, float]]:
    r = _yahoo_chart(symbol, range_, "1d")
    out = {}
    for t, c in zip(r["timestamp"], r["indicators"]["quote"][0]["close"]):
        if c is not None and c > 0:
            out[dt.datetime.fromtimestamp(t, dt.timezone.utc).date()] = c
    return sorted(out.items())


def fx_closes(pair):
    b = bt.fetch_bars(pair, "20y")
    return list(zip(b.dates, b.close))


def month_ends(series):
    """Last close of each calendar month."""
    out = {}
    for d, c in series:
        out[(d.year, d.month)] = (d, c)
    return [out[k] for k in sorted(out)]


# ----------------------------------------------------------------- stats ---

def summary(rets):
    if len(rets) < 3:
        return None
    m = st.mean(rets)
    sd = st.pstdev(rets) or 1e-12
    return {"n": len(rets), "mean": m, "t": m / (sd / math.sqrt(len(rets))), "win": sum(r > 0 for r in rets) / len(rets)}


def shuffle_p(positions, raw, cost, reps=2000, seed=11):
    """p-value: how often shuffled positions (same mix) beat the rule's net mean."""
    rng = random.Random(seed)
    actual = st.mean(p * r - (cost if p else 0) for p, r in zip(positions, raw))
    pos = list(positions)
    better = 0
    for _ in range(reps):
        rng.shuffle(pos)
        if st.mean(p * r - (cost if p else 0) for p, r in zip(pos, raw)) >= actual:
            better += 1
    return better / reps


def by_period(dates, nets):
    unseen = [n for d, n in zip(dates, nets) if d < SEEN_FROM]
    seen = [n for d, n in zip(dates, nets) if d >= SEEN_FROM]
    recent = [n for d, n in zip(dates, nets) if d >= RECENT_FROM]
    return summary(unseen), summary(seen), summary(recent)


def fmt(s, scale=100, unit="%"):
    if not s:
        return "            -           "
    return f"{s['n']:5d} {s['mean'] * scale:+7.3f}{unit} t={s['t']:+5.1f} {s['win']:4.0%}"


# ------------------------------------------------------------- pattern 1 ---

def index_reversal(name, symbol, cost=0.0002):
    s = closes(symbol)
    dates, raw, pos = [], [], []
    for (d0, c0), (d1, c1), (d2, c2) in zip(s, s[1:], s[2:]):
        today = math.log(c1 / c0)
        dates.append(d2)
        raw.append(math.log(c2 / c1))
        pos.append(1 if today < 0 else 0)
    nets = [p * r - cost for p, r in zip(pos, raw) if p]
    tdates = [d for d, p in zip(dates, pos) if p]
    # Excess over holding on all days: does a down day really lead to a better next day?
    unseen, seen, recent = by_period(tdates, nets)
    all_days = summary([r for d, r in zip(dates, raw) if d < SEEN_FROM])
    up_after_up = summary([r for d, r, p in zip(dates, raw, pos) if d < SEEN_FROM and not p])
    pre_pos = [p for d, p in zip(dates, pos) if d < SEEN_FROM]
    pre_raw = [r for d, r in zip(dates, raw) if d < SEEN_FROM]
    p_unseen = shuffle_p(pre_pos, pre_raw, cost)
    print(f"{name:11s} buy after down day | unseen {fmt(unseen)} | seen {fmt(seen)} | 2023+ {fmt(recent)} | p(unseen)={p_unseen:.3f}")
    print(f"{'':11s} unseen period, any day: {fmt(all_days)}   after an up day: {fmt(up_after_up)}")
    # Stability: by 5-year block, next-day mean after down vs after up days
    blocks = {}
    for d, r, p in zip(dates, raw, pos):
        k = (d.year - 1997) // 5 * 5 + 1997
        blocks.setdefault(k, ([], []))[0 if p else 1].append(r)
    line = "  ".join(f"{k}-{k + 4}: {100 * (st.mean(a) - st.mean(b)):+.3f}" for k, (a, b) in sorted(blocks.items()))
    print(f"{'':11s} after-down minus after-up, %/day by period: {line}")


# ------------------------------------------------------------- pattern 2/3 ---

def monthly_rule(name, series, direction, cost, rates=None, pair=None, verbose=True):
    """direction: -1 = reversal (bet against last month), +1 = momentum."""
    me = month_ends(series)
    dates, raw, pos, nets = [], [], [], []
    for (d0, c0), (d1, c1), (d2, c2) in zip(me, me[1:], me[2:]):
        last = math.log(c1 / c0)
        nxt = math.log(c2 / c1)
        p = direction * (1 if last > 0 else -1)
        carry_part = 0.0
        if rates and pair:
            b, q = split_pair(pair)
            rb, rq = carry.rate_on(rates[b], d1.year, d1.month), carry.rate_on(rates[q], d1.year, d1.month)
            if rb is not None and rq is not None:
                carry_part = (p * (rb - rq) - MARKUP) * (d2 - d1).days / 365
        dates.append(d2)
        raw.append(nxt + p * carry_part)  # carry folded so that p * raw includes it
        pos.append(p)
        nets.append(p * nxt + carry_part - cost)
    unseen, seen, recent = by_period(dates, nets)
    pre = [(p, r) for d, p, r in zip(dates, pos, raw) if d < SEEN_FROM]
    p_unseen = shuffle_p([p for p, _ in pre], [r for _, r in pre], cost) if len(pre) > 20 else float("nan")
    if verbose:
        print(f"{name:11s} | unseen {fmt(unseen)} | seen {fmt(seen)} | 2023+ {fmt(recent)} | p(unseen)={p_unseen:.3f}")
    return unseen, seen, p_unseen


def main():
    print("Columns: trades, mean net return per trade, t-stat, win rate. Unseen = before Dec 2016;")
    print("seen = Dec 2016 onward (where the hint was found); p = chance shuffled positions do as well.\n")

    print("1) Stock indices: buy at the close after a down day, sell next close (0.02% cost)")
    for name, sym in (("S&P 500", "^GSPC"), ("Nasdaq 100", "^NDX")):
        index_reversal(name, sym)

    print("\n2) Currency crosses: monthly reversal (bet against last month), spread + carry")
    with ThreadPoolExecutor(4) as ex:
        fx = dict(zip(FX_PAIRS, ex.map(fx_closes, FX_PAIRS)))
    rates, warnings = carry.load_rates(sorted({c for p in FX_PAIRS for c in split_pair(p)}))
    for w in warnings:
        print("warning:", w)
    for p in HINT_FX:
        monthly_rule(p, fx[p], -1, bt.SPREAD.get(p, bt.DEFAULT_SPREAD), rates, p)
    others = []
    for p in FX_PAIRS[3:]:
        u, s, _ = monthly_rule(p, fx[p], -1, bt.SPREAD.get(p, bt.DEFAULT_SPREAD), rates, p, verbose=False)
        others.append((p, u, s))
    pos_u = sum(1 for _, u, _ in others if u and u["mean"] > 0)
    pos_s = sum(1 for _, _, s in others if s and s["mean"] > 0)
    print(f"{'other 12':11s} | monthly reversal positive in {pos_u}/12 pairs unseen, {pos_s}/12 seen "
          f"(avg {100 * st.mean(u['mean'] for _, u, _ in others if u):+.3f}% unseen, "
          f"{100 * st.mean(s['mean'] for _, _, s in others if s):+.3f}% seen)")

    print("\n3) Monthly momentum (bet with last month)")
    monthly_rule("Bitcoin", closes("BTC-USD", "20y"), +1, 0.002)
    monthly_rule("Crude oil", closes("CL=F", "30y"), +1, 0.0005)


if __name__ == "__main__":
    main()
