"""How do US news releases move currencies, and does the first reaction continue?

    python research/news.py

Events (exact dates from FRED's release calendar and federalreserve.gov):
  US jobs report (Employment Situation) 8:30 ET, CPI 8:30 ET, retail sales
  8:30 ET, Fed decisions (FOMC) 14:00 ET.
Prices: Yahoo hourly bars, about 2 years (Yahoo's limit), USD pairs.

We have no forecasts, so the surprise is read from the market itself: the
move in the release hour (8:00-9:00 ET, or 14:00-15:00 ET for the Fed) shows
which way the news surprised. Then: does price keep going (follow-through) or
give it back over the next 1, 4 and 24 hours and 3 days?

All moves are in "USD terms": + means the dollar rose. Each event is scored on
the average of 7 major USD pairs (a dollar-index stand-in) plus per pair.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import statistics as st
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forex_agent import backtest as bt  # noqa: E402
from forex_agent.data import _yahoo_chart, spike_mask, split_pair  # noqa: E402

HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
MAJORS = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CAD", "AUD/USD", "USD/CHF", "NZD/USD"]
RELEASES = {"jobs report": (50, 8), "CPI": (10, 8), "retail sales": (9, 8)}  # FRED release id, ET hour of bar
HORIZONS = [("1h", 1), ("4h", 4), ("24h", 24), ("3d", 72)]
MONTHS = ("January February March April May June July August September October November December").split()


def fred_release_dates(rid: int) -> list[dt.date]:
    url = f"https://fred.stlouisfed.org/releases/calendar?rid={rid}&vs=2024-01-01&ve=2026-12-31"
    r = subprocess.run(["curl", "-sf", "-m", "60", url], capture_output=True, text=True, timeout=90)
    text = re.sub(r"<[^>]+>", " ", r.stdout)
    out = set()
    for mon, day, year in re.findall(rf"({'|'.join(MONTHS)}) (\d+), (20\d\d)", text):
        out.add(dt.date(int(year), MONTHS.index(mon) + 1, int(day)))
    return sorted(d for d in out if d <= dt.date.today())


def events() -> list[tuple[str, dt.datetime]]:
    """(name, start of the hourly bar containing the release, in UTC)."""
    cache = HERE / "news_dates.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
    else:
        raw = {name: [d.isoformat() for d in fred_release_dates(rid)] for name, (rid, _) in RELEASES.items()}
        cache.write_text(json.dumps(raw, indent=1))
    out = []
    for name, (_, hour) in RELEASES.items():
        for d in raw[name]:
            out.append((name, dt.datetime.combine(dt.date.fromisoformat(d), dt.time(hour), ET)))
    for d in json.loads((HERE / "fomc_dates.json").read_text()):
        out.append(("Fed decision", dt.datetime.combine(dt.date.fromisoformat(d), dt.time(14), ET)))
    return sorted((n, t.astimezone(dt.timezone.utc)) for n, t in out)


def hourly(pair):
    b, q = split_pair(pair)
    r = _yahoo_chart(f"{b}{q}=X", "730d", "1h")
    c = r["indicators"]["quote"][0]["close"]
    rows = [(t, x) for t, x in zip(r["timestamp"], c) if x]
    bad = spike_mask([x for _, x in rows], 0.01)
    return [row for row, b_ in zip(rows, bad) if not b_]


def usd_sign(pair):
    return 1 if split_pair(pair)[0] == "USD" else -1


def main():
    with ThreadPoolExecutor(6) as ex:
        H = dict(zip(MAJORS, ex.map(hourly, MAJORS)))
    ev = events()
    first = max(v[0][0] for v in H.values())
    ev = [(n, t) for n, t in ev if t.timestamp() > first + 86400 * 5]
    print(f"Hourly data from {dt.datetime.fromtimestamp(first, dt.timezone.utc):%Y-%m-%d}; "
          f"{len(ev)} events: " + ", ".join(f"{n} {sum(1 for x, _ in ev if x == n)}" for n in
                                            ("jobs report", "CPI", "retail sales", "Fed decision")) + "\n")
    idx = {p: {t: i for i, (t, _) in enumerate(v)} for p, v in H.items()}
    spread = st.mean(bt.SPREAD[p] for p in MAJORS)

    def path(p, t0):
        """USD-terms log moves: release bar, then follow-through at each horizon."""
        i = idx[p].get(int(t0))
        rows = H[p]
        if i is None or i < 1 or i + 72 >= len(rows):
            return None
        s = usd_sign(p)
        react = s * math.log(rows[i][1] / rows[i - 1][1])
        fol = {h: s * math.log(rows[i + n][1] / rows[i][1]) for h, n in HORIZONS}
        return react, fol

    def basket(t0):
        ps = [path(p, t0) for p in MAJORS]
        ps = [x for x in ps if x]
        if len(ps) < 5:
            return None
        return st.mean(x[0] for x in ps), {h: st.mean(x[1][h] for x in ps) for h, _ in HORIZONS}

    # Baseline: same ET hour on weekdays with no event that day.
    event_days = {t.astimezone(ET).date() for _, t in ev}
    def control(hour):
        out = []
        t = dt.datetime.fromtimestamp(first + 86400 * 5, ET).replace(minute=0, second=0, microsecond=0)
        end = dt.datetime.now(ET) - dt.timedelta(days=4)
        d = t.date()
        while d < end.date():
            if d.weekday() < 5 and d not in event_days:
                x = basket(dt.datetime.combine(d, dt.time(hour), ET).timestamp())
                if x:
                    out.append(x)
            d += dt.timedelta(days=1)
        return out

    ctrl = {8: control(8), 14: control(14)}
    bp = lambda x: f"{x * 1e4:+5.1f}bp"

    print("1) How big is the release-hour move? (USD basket, average absolute move)")
    for name in ("jobs report", "CPI", "retail sales", "Fed decision"):
        hour = 14 if name == "Fed decision" else 8
        xs = [basket(t.timestamp()) for n, t in ev if n == name]
        xs = [x for x in xs if x]
        size = st.mean(abs(x[0]) for x in xs)
        base = st.mean(abs(x[0]) for x in ctrl[hour])
        print(f"   {name:13s} n={len(xs):2d}  {size * 1e4:5.1f}bp  vs {base * 1e4:4.1f}bp same hour on normal days "
              f"= {size / base:.1f}x")

    print("\n2) Does the first reaction continue? Average move after the release hour, in the direction of the")
    print("   release-hour move (+ = keeps going, - = gives back). USD basket.")
    hdr = "   " + " " * 26 + "".join(f"{h:>14s}" for h, _ in HORIZONS)
    print(hdr)
    def follow_line(label, xs, min_n=5):
        if len(xs) < min_n:
            print(f"   {label:26s} n={len(xs)} (too few)")
            return
        cells = []
        for h, _ in HORIZONS:
            v = [math.copysign(1, r) * f[h] for r, f in xs]
            m = st.mean(v)
            t = m / (st.pstdev(v) / math.sqrt(len(v))) if st.pstdev(v) else 0
            cells.append(f"{bp(m)} t{t:+.1f}".rjust(14))
        print(f"   {label:26s}" + "".join(cells) + f"   n={len(xs)}")

    allx = []
    for name in ("jobs report", "CPI", "retail sales", "Fed decision"):
        xs = [x for x in (basket(t.timestamp()) for n, t in ev if n == name) if x]
        allx += [(name, x) for x in xs]
        follow_line(name, xs)
    follow_line("all news events", [x for _, x in allx])
    big = []
    for name, x in allx:
        hour = 14 if name == "Fed decision" else 8
        base = st.mean(abs(c[0]) for c in ctrl[hour])
        if abs(x[0]) >= 2 * base:
            big.append(x)
    follow_line("big reactions (>=2x normal)", big)
    follow_line("control: 8-9am ET, no news", ctrl[8])
    follow_line("control: 2-3pm ET, no news", ctrl[14])

    print(f"\n   Trading cost: about {spread * 1e4:.1f}bp round trip on majors (more right after news).")

    print("\n3) Per pair, all news events: release-hour size and 24h follow-through")
    for p in MAJORS:
        xs = []
        for n, t in ev:
            x = path(p, t.timestamp())
            if x:
                xs.append(x)
        size = st.mean(abs(r) for r, _ in xs)
        v = [math.copysign(1, r) * f["24h"] for r, f in xs]
        m = st.mean(v)
        tt = m / (st.pstdev(v) / math.sqrt(len(v)))
        print(f"   {p:8s} n={len(xs):3d}  release hour {size * 1e4:5.1f}bp | next 24h in that direction {bp(m)} t{tt:+.1f}")


if __name__ == "__main__":
    main()
