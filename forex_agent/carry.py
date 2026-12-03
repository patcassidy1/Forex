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
import json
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


CACHE = Path(__file__).resolve().parent / "rates_cache.json"


def _parse_fred_csv(text: str) -> dict[tuple[int, int], float]:
    out = {}
    for row in list(csv.reader(io.StringIO(text)))[1:]:
        try:
            out[(int(row[0][:4]), int(row[0][5:7]))] = float(row[1]) / 100
        except (ValueError, IndexError):
            pass
    return out


def _download(url: str) -> str:
    """FRED rejects some clients (including fake browser user agents) but serves plain curl reliably."""
    import subprocess
    import time
    errors = []
    for attempt in range(3):
        try:
            r = subprocess.run(["curl", "-sf", "-m", "60", url],
                               capture_output=True, text=True, timeout=90)
            if r.returncode == 0 and r.stdout.startswith(("DATE", "observation_date")):
                return r.stdout
            errors.append(f"curl exit {r.returncode}")
        except (OSError, subprocess.TimeoutExpired) as e:
            errors.append(f"curl: {e}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode()
        except OSError as e:
            errors.append(f"urllib: {e}")
        time.sleep(3 * (attempt + 1))
    raise OSError("; ".join(errors))


def fred_rates(ccy: str) -> dict[tuple[int, int], float]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=IR3TIB01{FRED_CODE[ccy]}M156N"
    return _parse_fred_csv(_download(url))


def load_rates(ccys) -> tuple[dict, list[str]]:
    """Rates per currency, falling back to the bundled cache when FRED is unreachable."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rates, warnings = {}, []
    for c in ccys:
        try:
            rates[c] = fred_rates(c)
        except OSError as e:
            if c not in cache:
                raise
            rates[c] = {tuple(map(int, k.split("-"))): v for k, v in cache[c].items()}
            warnings.append(f"{c}: FRED unreachable ({str(e)[:80]}); using saved rates")
    return rates, warnings


def save_cache(rates: dict) -> None:
    CACHE.write_text(json.dumps({c: {f"{y}-{m:02d}": v for (y, m), v in sorted(r.items()) if y >= 2010}
                                 for c, r in rates.items()}, indent=0))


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
    rates, warnings = load_rates(ccys)  # one at a time: FRED drops parallel requests
    with ThreadPoolExecutor(4) as ex:
        bars = dict(zip(pairs, ex.map(bt.fetch_bars, pairs)))
    load.warnings = warnings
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


def _nightly(pair: str, net: float, px_last: dict[str, float], units: int = 5000) -> float | None:
    """USD per night for `units` of the pair's base currency earning `net` per year."""
    upb = usd_per_base(pair, px_last)
    return units * upb * net / 365 if upb else None


def monthly_report(cfg: dict) -> str:
    """Information-only: which side of each pair earns or pays overnight financing."""
    c = {"markup": 0.015, **cfg.get("carry", {})}
    pairs = [p.upper() for p in cfg["trading"]["pairs"]]
    ccys = sorted({x for p in pairs for x in split_pair(p)})
    rates, warnings = load_rates(ccys)
    from .data import fetch_pair
    with ThreadPoolExecutor(6) as ex:
        px_last = dict(zip(pairs, ex.map(lambda p: fetch_pair(p).hourly[-1][1], pairs)))
    statements = {k.upper(): v for k, v in cfg.get("financing", {}).items()}
    today = dt.date.today()
    m = c["markup"]

    def sides(lag):
        out = {}
        for p in pairs:
            b, q = split_pair(p)
            rb, rq = rate_on(rates[b], today.year, today.month, lag), rate_on(rates[q], today.year, today.month, lag)
            if rb is None or rq is None:
                continue
            gap = rb - rq
            long_net, short_net = gap - m, -gap - m
            earn = "BUY" if long_net > 0 else "SELL" if short_net > 0 else None
            out[p] = {"gap": gap, "long": long_net, "short": short_net, "earn": earn, "rb": rb, "rq": rq}
        return out

    now, before = sides(0), sides(1)
    lines = [f"Overnight financing guide for {today:%B %Y} (information only, not a trading plan)",
             "Per 5,000 units per night, after forex.com's ~1.5%/yr markup. [brackets] = your statements.", ""]
    changes = []
    for p in pairs:
        n, o = now.get(p), before.get(p)
        if n and o and n["earn"] != o["earn"]:
            was = f"{o['earn']} earned" if o["earn"] else "both sides cost"
            is_ = f"{n['earn']} earns" if n["earn"] else "both sides cost"
            changes.append(f"  {p}: {was} -> now {is_}")
    lines += ["Changes since last month:"] + (changes or ["  none"]) + [""]

    def stmt(p, side):
        v = statements.get(p, {}).get("long" if side == "BUY" else "short")
        return f" [{'+' if v >= 0 else '-'}${abs(v):.2f}]" if v is not None else ""

    earners = sorted((v for v in now.items() if v[1]["earn"]), key=lambda kv: -max(kv[1]["long"], kv[1]["short"]))
    lines.append("Earns you interest (the other side costs more):")
    for p, v in earners:
        side = v["earn"]
        net = v["long"] if side == "BUY" else v["short"]
        other = v["short"] if side == "BUY" else v["long"]
        e, o = _nightly(p, net, px_last), _nightly(p, other, px_last)
        lines.append(f"  {side:4} {p:8} +${e:.2f}{stmt(p, side)} | other side -${abs(o):.2f}"
                     f"{stmt(p, 'SELL' if side == 'BUY' else 'BUY')}  (rate gap {abs(v['gap']):.1%})")
    costly = [(p, v) for p, v in now.items() if not v["earn"]]
    if costly:
        lines += ["", "Costs you either way (gap smaller than the markup):"]
        for p, v in costly:
            lb, sb = _nightly(p, v["long"], px_last), _nightly(p, v["short"], px_last)
            lines.append(f"  {p:8} buy -${abs(lb):.2f}{stmt(p, 'BUY')} | sell -${abs(sb):.2f}{stmt(p, 'SELL')}")

    stale = [f"{ccy} {y}-{mo:02d}" for ccy, (y, mo) in rates_freshness(rates).items()
             if (today.year - y) * 12 + today.month - mo > 3]
    lines.append("")
    if stale:
        lines.append("Stale rate data (latest month on FRED): " + ", ".join(stale) +
                     ". Those pairs' figures may be off; check the app's financing rates.")
    for w in warnings:
        lines.append("Note: " + w)
    lines.append("Use this to avoid paying financing on trades you'd make anyway. Carry as a strategy lost "
                 "~2%/yr in 2008-2016 at forex.com costs, so it is not a reason to trade by itself.")
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="forex_agent.carry")
    ap.add_argument("--config", type=Path, default=ROOT / "config.toml")
    args = ap.parse_args()
    print(monthly_report(tomllib.load(open(args.config, "rb"))))


if __name__ == "__main__":
    main()
