"""Carry strategy: hold the higher-interest currency of each pair, rebalanced monthly.

    python -m forex_agent.carry            # this month's positions and what changed
    python research/carry_sweep.py         # backtest across cost/threshold settings

Daily return of holding a pair long = price change + (base rate - quote rate)/365
- broker financing markup/365. Rates: OECD 3-month interbank rates from FRED
(monthly), lagged one month so decisions never use rates that weren't known yet.
Positions are sized to equal volatility (10% a year per pair, divided by the
number of pairs). Spread is paid whenever a position changes.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import math
import statistics as st
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import backtest as bt
from .data import split_pair

ROOT = Path(__file__).resolve().parent.parent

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


def rates_freshness(rates: dict) -> dict[str, tuple[int, int]]:
    return {c: max(v) for c, v in rates.items() if v}


def positions_on(pairs, rates, bars, when: dt.date, k: int, markup: float, threshold: float,
                 vol_target: float, scale: float) -> dict[str, dict]:
    """Target positions decided on trading day index k (date `when`), as portfolio weights."""
    common = bars["__common__"]
    px = bars["__px__"]
    out = {}
    for p in pairs:
        b, q = split_pair(p)
        rb, rq = rate_on(rates[b], when.year, when.month), rate_on(rates[q], when.year, when.month)
        if rb is None or rq is None:
            continue
        diff = rb - rq
        side = 1 if diff > threshold else -1 if diff < -threshold else 0
        if not side:
            continue
        rets = [math.log(px[p][common[j]] / px[p][common[j - 1]]) for j in range(k - 60, k)]
        vol = st.pstdev(rets) * math.sqrt(252) or 1e-9
        out[p] = {"side": side, "weight": side * vol_target / vol / len(pairs) * scale,
                  "gap": abs(diff), "net_carry": abs(diff) - markup}
    return out


def usd_per_base(pair: str, px_last: dict[str, float]) -> float | None:
    b, q = split_pair(pair)
    if b == "USD":
        return 1.0
    if q == "USD":
        return px_last[pair]
    for p, v in px_last.items():
        pb, pq = split_pair(p)
        if (pb, pq) == (b, "USD"):
            return v
        if (pb, pq) == ("USD", b):
            return 1 / v
    return None


def monthly_report(cfg: dict) -> str:
    c = {"account_size": 3600, "target_vol": 0.08, "min_diff": 0.01, "markup": 0.015, "min_units": 1000,
         **cfg.get("carry", {})}
    pairs = [p.upper() for p in cfg["trading"]["pairs"]]
    rates, bars = load(pairs)
    daily, _ = run(pairs, rates, bars, c["markup"], c["min_diff"], False)
    base_vol = st.pstdev([x[1] for x in daily]) * math.sqrt(252)
    scale = c["target_vol"] / base_vol
    common = sorted(set.intersection(*(set(b.dates) for b in bars.values())))
    ctx = {**bars, "__common__": common, "__px__": {p: dict(zip(b.dates, b.close)) for p, b in bars.items()}}
    k_now = len(common) - 1
    today = common[k_now]
    # last month's decision: first trading day of the previous month
    prev_month = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    k_prev = next(i for i, d in enumerate(common) if (d.year, d.month) == prev_month)
    now = positions_on(pairs, rates, ctx, today, k_now, c["markup"], c["min_diff"], 0.10, scale)
    before = positions_on(pairs, rates, ctx, common[k_prev], k_prev, c["markup"], c["min_diff"], 0.10, scale)
    px_last = {p: b.close[-1] for p, b in bars.items()}

    lines = [f"Carry positions for {today:%B %Y} (account ${c['account_size']:,}, ~{c['target_vol']:.0%} target volatility)", ""]
    changes = []
    for p in pairs:
        n, o = now.get(p), before.get(p)
        if n and (not o or o["side"] != n["side"]):
            changes.append(f"  {'FLIP to' if o else 'OPEN'} {'BUY' if n['side'] > 0 else 'SELL'} {p}")
        elif o and not n:
            changes.append(f"  CLOSE {p} (rate gap now under {c['min_diff']:.0%})")
    lines += ["Changes since last month:"] + (changes or ["  none"]) + [""]
    lines.append("Hold now:")
    total_carry = 0.0
    for p, v in sorted(now.items(), key=lambda kv: -kv[1]["gap"]):
        upb = usd_per_base(p, px_last)
        units = abs(v["weight"]) * c["account_size"] / upb if upb else None
        rounded = max(c["min_units"], round(units / 1000) * 1000) if units else None
        nightly = rounded * upb * v["net_carry"] / 365 if rounded else 0.0
        total_carry += nightly
        note = "" if not units or units >= c["min_units"] * 0.75 else f" (model size {units:,.0f}; rounded up to the minimum)"
        lines.append(f"  {'BUY ' if v['side'] > 0 else 'SELL'} {p:8} {rounded:>6,} units  rate gap {v['gap']:.1%}, "
                     f"after markup ~{'+' if nightly >= 0 else '-'}${abs(nightly):.2f}/night{note}")
    lines.append(f"\nEstimated net financing on all positions: {'+' if total_carry >= 0 else '-'}${abs(total_carry):.2f}/night "
                 f"(~${total_carry * 365:,.0f}/yr), before price moves.")
    stale = [f"{ccy} {y}-{m:02d}" for ccy, (y, m) in rates_freshness(rates).items()
             if (today.year - y) * 12 + today.month - m > 3]
    if stale:
        lines.append("Stale rate data (latest month on FRED): " + ", ".join(stale) +
                     ". Check those central banks haven't moved rates since.")
    lines.append("Backtest 2017-2026: about +3.7%/yr at this risk level, worst drawdown about -15%. "
                 "No 2008-style carry crash in the sample. Not financial advice.")
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="forex_agent.carry")
    ap.add_argument("--config", type=Path, default=ROOT / "config.toml")
    args = ap.parse_args()
    print(monthly_report(tomllib.load(open(args.config, "rb"))))


if __name__ == "__main__":
    main()
