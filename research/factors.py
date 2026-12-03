"""Six strategy ideas from currency research, tested on 12 currencies vs USD.

    python research/factors.py

1. Carry with a fear filter: carry, but step aside when the VIX spikes
   (monthly check and a daily check).
2. Value: buy currencies that got cheap over 5 years after adjusting for
   inflation (real exchange rate), sell the ones that got expensive.
3. Cross-currency momentum: hold the best 4 performers of the last 3 / 12
   months, sell the worst 4.
4. Dollar carry: one bet on USD vs all 12, long USD when US rates are above
   the basket average, short when below.
5. Carry momentum: run carry only when carry made money over the last 3 / 12
   months.
6. Fed meetings: short USD vs 6 majors on the day before, and the day of,
   each scheduled FOMC announcement.

All portfolios rebalance monthly using information known at the previous
month-end (rates and CPI lagged), pay forex.com spreads on every change, and
earn/pay carry minus a 1.5%/yr markup. Each is compared with random
portfolios of the same shape. In-sample = first 70% of the period, out-of-
sample = last 30%.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import re
import statistics as st
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forex_agent import backtest as bt  # noqa: E402
from forex_agent import carry  # noqa: E402
from forex_agent.data import _yahoo_chart, split_pair  # noqa: E402

HERE = Path(__file__).resolve().parent
PAIR = {"EUR": "EUR/USD", "GBP": "GBP/USD", "JPY": "USD/JPY", "CAD": "USD/CAD", "AUD": "AUD/USD",
        "CHF": "USD/CHF", "NZD": "NZD/USD", "SEK": "USD/SEK", "NOK": "USD/NOK", "MXN": "USD/MXN",
        "ZAR": "USD/ZAR", "HUF": "USD/HUF"}
CCYS = list(PAIR)
MAJORS = ["EUR", "GBP", "JPY", "CAD", "AUD", "CHF"]
CPI_SERIES = {"USD": "CPIAUCSL", "EUR": "CP0000EZ19M086NEST", "GBP": "GBRCPIALLMINMEI",
              "JPY": "JPNCPIALLMINMEI", "CAD": "CANCPIALLMINMEI", "AUD": "AUSCPIALLQINMEI",
              "CHF": "CHECPIALLMINMEI", "NZD": "NZLCPIALLQINMEI", "SEK": "SWECPIALLMINMEI",
              "NOK": "NORCPIALLMINMEI", "MXN": "MEXCPIALLMINMEI", "ZAR": "ZAFCPIALLMINMEI",
              "HUF": "HUNCPIALLMINMEI"}
MARKUP = 0.015
VOL_TARGET = 0.10
MONTHS = ("January February March April May June July August September October November December").split()


# ------------------------------------------------------------------ data ---

def load_cpi() -> dict[str, dict[tuple[int, int], float]]:
    """Monthly CPI index per currency (quarterly series forward-filled). Series that
    stop early are extended at their last 12-month inflation rate (noted in README)."""
    cache = HERE / "cpi_cache.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
    else:
        raw = {}
        for ccy, sid in CPI_SERIES.items():
            raw[ccy] = carry._download(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        cache.write_text(json.dumps(raw))
    out = {}
    for ccy, text in raw.items():
        s = {}
        for line in text.strip().splitlines()[1:]:
            d, _, v = line.partition(",")
            try:
                s[(int(d[:4]), int(d[5:7]))] = float(v)
            except ValueError:
                pass
        # forward-fill gaps (quarterly) and extend to 2027 at the last yoy rate
        keys = sorted(s)
        y, m = keys[0]
        last = keys[-1]
        yoy = s[last] / s.get((last[0] - 1, last[1]), s[last])
        filled, prev = {}, None
        while (y, m) <= (2027, 12):
            if (y, m) in s:
                prev = s[(y, m)]
            elif (y, m) > last:
                prev = prev * yoy ** (1 / 12)
            filled[(y, m)] = prev
            m += 1
            if m > 12:
                y, m = y + 1, 1
        out[ccy] = filled
    return out


def load_fomc() -> list[dt.date]:
    """Scheduled FOMC announcement days (last day of each meeting), 2006 onward."""
    cache = HERE / "fomc_dates.json"
    if cache.exists():
        return [dt.date.fromisoformat(d) for d in json.loads(cache.read_text())]

    def get(url):
        r = subprocess.run(["curl", "-sf", "-m", "60", url], capture_output=True, text=True, timeout=90)
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.stdout))

    month_re = "|".join(MONTHS)
    abbr = {m[:3]: i + 1 for i, m in enumerate(MONTHS)}
    dates = set()
    # Historical pages: "March 14-15 Meeting", "January 31-February 1 Meeting"
    hist = re.compile(rf"({month_re})\s+(\d+)(?:-(?:({month_re})\s+)?(\d+))?\s+Meeting")
    for year in range(2006, 2021):
        text = get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm")
        for m1, d1, m2, d2 in hist.findall(text):
            dates.add(dt.date(year, MONTHS.index(m2 or m1) + 1, int(d2 or d1)))
    # Current calendar page: "March 21-22*", "Jan/Feb 31-1", followed by "Statement"
    text = get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
    chunks = re.split(r"(\d{4}) FOMC Meetings", text)
    cal = re.compile(rf"({month_re}|[A-Z][a-z]{{2}}/[A-Z][a-z]{{2}})\s+(\d+)(?:-(\d+))?\*?\s+Statement")
    for k in range(1, len(chunks) - 1, 2):
        year = int(chunks[k])
        if year < 2021:
            continue
        for mon, d1, d2 in cal.findall(chunks[k + 1]):
            month = abbr[mon.split("/")[-1][:3]] if "/" in mon else MONTHS.index(mon) + 1
            dates.add(dt.date(year, month, int(d2 or d1)))
    out = sorted(d for d in dates if d <= dt.date.today())
    cache.write_text(json.dumps([d.isoformat() for d in out]))
    return out


class Data:
    def __init__(self):
        pairs = list(PAIR.values())
        with ThreadPoolExecutor(6) as ex:
            bars = dict(zip(pairs, ex.map(lambda p: bt.fetch_bars(p, "20y"), pairs)))
        self.rates, warnings = carry.load_rates(["USD"] + CCYS)
        for w in warnings:
            print("warning:", w)
        self.cpi = load_cpi()
        vix = _yahoo_chart("^VIX", "20y", "1d")
        self.vix = {dt.datetime.fromtimestamp(t, dt.timezone.utc).date(): c
                    for t, c in zip(vix["timestamp"], vix["indicators"]["quote"][0]["close"]) if c}
        self.dates = sorted(set.intersection(*(set(b.dates) for b in bars.values())))
        # price of 1 unit of each currency in USD
        self.px = {}
        for ccy, p in PAIR.items():
            m = dict(zip(bars[p].dates, bars[p].close))
            self.px[ccy] = [m[d] if split_pair(p)[0] == ccy else 1 / m[d] for d in self.dates]
        self.ret = {c: [0.0] + [math.log(x[i] / x[i - 1]) for i in range(1, len(x))] for c, x in self.px.items()}
        self.fomc = load_fomc()

    def rate(self, ccy, d, lag=1):
        return carry.rate_on(self.rates[ccy], d.year, d.month, lag)

    def vol(self, ccy, k, n=60):
        return (st.pstdev(self.ret[ccy][k - n:k]) * math.sqrt(252)) or 1e-9


# ------------------------------------------------------------- engine ---

def run(data: Data, signal, start: dt.date, daily_gate=None):
    """signal(k, d) -> {ccy: side or weight} at a month's first trading day k
    (using information through day k-1). Positions are vol-scaled so each
    full-size position runs at VOL_TARGET / 12. daily_gate(k) -> bool: hold
    positions on day k (False = flat that day, re-entering costs spread)."""
    pos = {c: 0.0 for c in CCYS}
    target = dict(pos)
    out = []
    month = None
    for k in range(1, len(data.dates)):
        d, dp = data.dates[k], data.dates[k - 1]
        if d < start:
            continue
        gap = (d - dp).days
        pnl = 0.0
        for c, w in pos.items():
            if w:
                pnl += w * data.ret[c][k]
                rd = data.rate(c, d), data.rate("USD", d)
                if None not in rd:
                    pnl += w * (rd[0] - rd[1]) * gap / 365
                pnl -= abs(w) * MARKUP * gap / 365
        if (d.year, d.month) != month:
            month = (d.year, d.month)
            sig = signal(k, d) or {}
            target = {c: sig.get(c, 0.0) * VOL_TARGET / data.vol(c, k) / len(CCYS) for c in CCYS}
        new = target if (daily_gate is None or daily_gate(k)) else {c: 0.0 for c in CCYS}
        for c in CCYS:
            pnl -= abs(new[c] - pos[c]) * bt.SPREAD.get(PAIR[c], bt.DEFAULT_SPREAD) / 2
        pos = dict(new)
        out.append((d, pnl))
    return out


def perf(series):
    r = [x for _, x in series]
    if len(r) < 60 or not any(r):
        return None
    mean, sd = st.mean(r) * 252, st.pstdev(r) * math.sqrt(252)
    eq = peak = dd = 0.0
    for x in r:
        eq += x
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return {"ret": mean, "vol": sd, "sharpe": mean / sd if sd else 0.0, "dd": math.exp(dd) - 1}


def split(series, cutoff):
    return [x for x in series if x[0] < cutoff], [x for x in series if x[0] >= cutoff]


def fmt(p):
    if not p:
        return "        -        "
    return f"{100 * p['ret']:+5.1f}%/yr Sharpe {p['sharpe']:+.2f} maxDD {100 * p['dd']:4.0f}%"


def report(name, data, series, cutoff, rand_sharpes=None):
    ins, oos = split(series, cutoff)
    a, i, o = perf(series), perf(ins), perf(oos)
    line = f"{name:34s} all {fmt(a)} | in {fmt(i)} | out {fmt(o)}"
    if rand_sharpes:
        p = sum(s >= a["sharpe"] for s in rand_sharpes) / len(rand_sharpes)
        line += f" | random beats it {p:.0%}"
    print(line, flush=True)
    return a, i, o


# ------------------------------------------------------------ signals ---

def carry_signal(data, min_diff=0.01):
    def f(k, d):
        out = {}
        for c in CCYS:
            rc, ru = data.rate(c, d), data.rate("USD", d)
            if rc is not None and ru is not None and abs(rc - ru) >= min_diff:
                out[c] = 1.0 if rc > ru else -1.0
        return out
    return f


def ranked(scores: dict[str, float], n=4):
    s = sorted((v, c) for c, v in scores.items() if v is not None)
    if len(s) < 2 * n:
        return {}
    out = {c: -1.0 for _, c in s[:n]}
    out.update({c: 1.0 for _, c in s[-n:]})
    return out


def momentum_signal(data, months):
    def f(k, d):
        look = 21 * months
        if k - look < 1:
            return {}
        return ranked({c: math.log(data.px[c][k - 1] / data.px[c][k - 1 - look]) for c in CCYS})
    return f


def value_signal(data):
    def f(k, d):
        # real exchange rate 5 years ago vs now, CPI lagged 2 months
        k5 = k - 1 - 5 * 252
        if k5 < 0:
            return {}
        d5 = data.dates[k5]
        def ym(x, lag=2):
            y, m = x.year, x.month - lag
            while m <= 0:
                y, m = y - 1, m + 12
            return y, m
        scores = {}
        for c in CCYS:
            try:
                q_now = math.log(data.px[c][k - 1] * data.cpi[c][ym(d)] / data.cpi["USD"][ym(d)])
                q_then = math.log(data.px[c][k5] * data.cpi[c][ym(d5)] / data.cpi["USD"][ym(d5)])
            except (KeyError, TypeError):
                continue
            scores[c] = -(q_now - q_then)   # got cheaper in real terms -> buy
        return ranked(scores)
    return f


def dollar_carry_signal(data):
    def f(k, d):
        rs = [data.rate(c, d) for c in CCYS]
        ru = data.rate("USD", d)
        if ru is None or None in rs:
            return {}
        side = 1.0 if st.mean(rs) > ru else -1.0      # foreign rates higher -> short USD
        return {c: side for c in CCYS}
    return f


def gated(signal, gate):
    return lambda k, d: signal(k, d) if gate(k, d) else {}


# ------------------------------------------------------------ randoms ---

def random_sharpes(data, start, shape, reps=100, seed=9):
    """Sharpe ratios of random portfolios. shape: 'ranked' (4 long, 4 short),
    'signs' (random +/-1 for every currency), 'dollar' (all same random side)."""
    rng = random.Random(seed)
    out = []
    for _ in range(reps):
        def f(k, d):
            if shape == "ranked":
                cs = rng.sample(CCYS, 8)
                return {**{c: 1.0 for c in cs[:4]}, **{c: -1.0 for c in cs[4:]}}
            if shape == "dollar":
                s = rng.choice((1.0, -1.0))
                return {c: s for c in CCYS}
            return {c: rng.choice((1.0, -1.0)) for c in CCYS}
        p = perf(run(data, f, start))
        out.append(p["sharpe"] if p else 0.0)
    return out


def random_gate_sharpes(data, start, base_signal, flat_share, reps=100, seed=13):
    """Carry with randomly chosen flat months (same share as the real filter)."""
    rng = random.Random(seed)
    out = []
    for _ in range(reps):
        cache = {}
        def gate(k, d):
            key = (d.year, d.month)
            if key not in cache:
                cache[key] = rng.random() >= flat_share
            return cache[key]
        p = perf(run(data, gated(base_signal, gate), start))
        out.append(p["sharpe"] if p else 0.0)
    return out


# ---------------------------------------------------------------- FOMC ---

def fomc_test(data, cutoff):
    idx = {d: k for k, d in enumerate(data.dates)}
    cost = 2 * st.mean(bt.SPREAD.get(PAIR[c], bt.DEFAULT_SPREAD) for c in MAJORS) / 2  # round trip
    def day_ret(k):       # short USD vs 6 majors, equal weight, close k-1 -> close k
        return st.mean(data.ret[c][k] for c in MAJORS)
    def carry_ret(k, d):  # long 3 highest-rate majors, short 3 lowest
        rs = sorted((data.rate(c, d) or 0, c) for c in MAJORS)
        return st.mean(data.ret[c][k] for _, c in rs[3:]) - st.mean(data.ret[c][k] for _, c in rs[:3])
    days = [idx[d] for d in data.fomc if d in idx and idx[d] > 260]
    rng = random.Random(21)
    print(f"\n6) Fed meetings: {len(days)} scheduled announcements found, {data.fomc[0]} to {data.fomc[-1]}")
    fomc_set = set(days)
    others = [k for k in range(261, len(data.dates)) if k not in fomc_set and k - 1 not in fomc_set and k + 1 not in fomc_set]
    for label, fn in (("short USD, announcement day", lambda k: day_ret(k)),
                      ("short USD, day before", lambda k: day_ret(k - 1)),
                      ("high-rate minus low-rate majors, announcement day", lambda k: carry_ret(k, data.dates[k]))):
        v = [fn(k) - cost for k in days]
        e = [fn(k) - cost for k in days if data.dates[k] < cutoff]
        l = [fn(k) - cost for k in days if data.dates[k] >= cutoff]
        means = [st.mean(fn(rng.choice(others)) - cost for _ in days) for _ in range(1000)]
        p = sum(m >= st.mean(v) for m in means) / len(means)
        t = st.mean(v) / (st.pstdev(v) / math.sqrt(len(v)))
        print(f"   {label:50s} n={len(v)} {100 * st.mean(v):+.3f}%/trade t{t:+.1f} win {sum(x > 0 for x in v) / len(v):.0%}"
              f" | in {100 * st.mean(e):+.3f}% | out {100 * st.mean(l):+.3f}% | random days beat it {p:.0%}")


# ---------------------------------------------------------------- main ---

def main():
    data = Data()
    start = dt.date(2008, 1, 1)
    span = [d for d in data.dates if d >= start]
    cutoff = span[int(len(span) * 0.7)]
    print(f"Period {start} to {data.dates[-1]}; out-of-sample from {cutoff}. "
          f"Net of spread and carry; each portfolio targets ~{VOL_TARGET:.0%} vol at full size.\n")

    base = carry_signal(data)
    carry_series = run(data, base, start)
    rs_signs = random_sharpes(data, start, "signs")
    print("Baseline")
    report("carry (12 ccys vs USD)", data, carry_series, cutoff, rs_signs)

    print("\n1) Carry with a fear filter")
    vix_dates = sorted(data.vix)
    def vix_at(d):
        i = max(0, min(len(vix_dates) - 1, __import__("bisect").bisect_right(vix_dates, d) - 1))
        return data.vix[vix_dates[i]], i
    def monthly_vix_gate(k, d):
        v, i = vix_at(data.dates[k - 1])
        hist = sorted(data.vix[x] for x in vix_dates[max(0, i - 252):i])
        return not hist or v <= hist[int(0.8 * len(hist))]
    flat_m = 0
    months = 0
    seen = set()
    for k, d in enumerate(data.dates):
        if d >= start and (d.year, d.month) not in seen and k:
            seen.add((d.year, d.month))
            months += 1
            flat_m += not monthly_vix_gate(k, d)
    report("monthly: flat if VIX > its 1y 80th pct", data, run(data, gated(base, monthly_vix_gate), start), cutoff,
           random_gate_sharpes(data, start, base, flat_m / months))
    def daily_gate(k):
        v, i = vix_at(data.dates[k - 1])
        avg = st.mean(data.vix[x] for x in vix_dates[max(0, i - 50):i]) if i else v
        return v <= 1.25 * avg
    report("daily: flat while VIX > 1.25x its 50d avg", data, run(data, base, start, daily_gate=daily_gate), cutoff)

    print("\n2) Value (5-year real exchange rate change)")
    rs_ranked = random_sharpes(data, start, "ranked")
    v_start = data.dates[5 * 252 + 2]   # needs 5 years of prices first
    print(f"   (value starts {v_start}: prices begin Dec 2006)")
    value_series = run(data, value_signal(data), v_start)
    report("value: long 4 cheapest, short 4 dearest", data, value_series, cutoff,
           random_sharpes(data, v_start, "ranked", reps=60))
    carry_v = dict(carry_series)
    combo = [(d, (carry_v[d] + v) / 2) for d, v in value_series if d in carry_v]
    report("carry + value, 50/50", data, combo, cutoff)
    report("carry alone, same period", data, [(d, carry_v[d]) for d, _ in value_series if d in carry_v], cutoff)

    print("\n3) Cross-currency momentum")
    for m in (3, 12):
        report(f"momentum {m}m: long top 4, short bottom 4", data, run(data, momentum_signal(data, m), start), cutoff,
               rs_ranked)

    print("\n4) Dollar carry")
    report("long/short USD vs all 12 by avg rate gap", data, run(data, dollar_carry_signal(data), start), cutoff,
           random_sharpes(data, start, "dollar"))

    print("\n5) Carry momentum")
    cum = []
    total = 0.0
    for d, x in carry_series:
        total += x
        cum.append((d, total))
    cum_dates = [d for d, _ in cum]
    def carry_mom_gate(months_back):
        def g(k, d):
            import bisect
            end = bisect.bisect_left(cum_dates, d) - 1
            beg = bisect.bisect_left(cum_dates, d - dt.timedelta(days=30 * months_back)) - 1
            if end < 0 or beg < 0:
                return True
            return cum[end][1] - cum[beg][1] > 0
        return g
    for mb in (3, 12):
        g = carry_mom_gate(mb)
        flat = sum(1 for k, d in enumerate(data.dates) if d >= start and k and
                   (k == 1 or data.dates[k - 1].month != d.month) and not g(k, d))
        report(f"carry only if carry up over last {mb}m", data, run(data, gated(base, g), start), cutoff,
               random_gate_sharpes(data, start, base, flat / months))

    fomc_test(data, cutoff)


if __name__ == "__main__":
    main()
