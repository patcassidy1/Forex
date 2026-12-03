"""Upcoming high-impact US news, with how far it typically moves your pairs.

    python -m forex_agent.news                       # events in the next 48 hours
    python -m forex_agent.news --hours 24 --pair EUR/USD --stop 1.1500

Event times: FRED's release calendar (jobs report, CPI; 8:30 ET) and the
Fed's meeting calendar (decision 14:00 ET). Typical moves come from
research/news.py (2024-2026, hourly): the average release-hour move of the
dollar against the majors. Big surprises run about 2-3x the average.
News moves don't predict direction afterwards; this is a risk heads-up.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
MONTHS = ("January February March April May June July August September October November December").split()
# name: (FRED release id or None, ET time, typical release-hour USD move as a fraction)
EVENTS = {
    "US jobs report": (50, dt.time(8, 30), 0.0023),
    "US CPI (inflation)": (10, dt.time(8, 30), 0.0020),
    "Fed rate decision": (None, dt.time(14, 0), 0.0032),
}


def _get(url: str) -> str:
    r = subprocess.run(["curl", "-sf", "-m", "40", url], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise RuntimeError(f"{url}: curl exit {r.returncode}")
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.stdout))


def fred_dates(rid: int, start: dt.date, end: dt.date) -> list[dt.date]:
    text = _get(f"https://fred.stlouisfed.org/releases/calendar?rid={rid}&vs={start}&ve={end}")
    out = {dt.date(int(y), MONTHS.index(m) + 1, int(d))
           for m, d, y in re.findall(rf"({'|'.join(MONTHS)}) (\d+), (20\d\d)", text)}
    return sorted(d for d in out if start <= d <= end)


def fomc_dates(start: dt.date, end: dt.date) -> list[dt.date]:
    text = _get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
    abbr = {m[:3]: i + 1 for i, m in enumerate(MONTHS)}
    out = set()
    chunks = re.split(r"(\d{4}) FOMC Meetings", text)
    pat = re.compile(rf"({'|'.join(MONTHS)}|[A-Z][a-z]{{2}}/[A-Z][a-z]{{2}})\s+(\d+)(?:-(\d+))?\*?\s")
    for k in range(1, len(chunks) - 1, 2):
        year = int(chunks[k])
        if year < start.year or year > end.year:
            continue
        for mon, d1, d2 in pat.findall(chunks[k + 1]):
            month = abbr[mon.split("/")[-1][:3]] if "/" in mon else MONTHS.index(mon) + 1
            try:
                out.add(dt.date(year, month, int(d2 or d1)))
            except ValueError:
                pass
    return sorted(d for d in out if start <= d <= end)


def upcoming(hours: float, now: dt.datetime | None = None):
    now = now or dt.datetime.now(dt.timezone.utc)
    start, end = now.date() - dt.timedelta(days=1), (now + dt.timedelta(hours=hours)).date() + dt.timedelta(days=1)
    events, errors = [], []
    for name, (rid, t, size) in EVENTS.items():
        try:
            days = fred_dates(rid, start, end) if rid else fomc_dates(start, end)
        except Exception as e:  # noqa: BLE001 - one failed source shouldn't hide the others
            errors.append(f"{name}: {e}")
            continue
        for d in days:
            when = dt.datetime.combine(d, t, ET).astimezone(dt.timezone.utc)
            if now <= when <= now + dt.timedelta(hours=hours):
                events.append((when, name, size))
    return sorted(events), errors


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forex_agent.news")
    ap.add_argument("--hours", type=float, default=48)
    ap.add_argument("--pair", action="append", default=[], help="show typical move in pips for this pair")
    ap.add_argument("--stop", type=float, action="append", default=[],
                    help="stop price for the matching --pair (same order)")
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    events, errors = upcoming(a.hours, now)
    print(f"NEWS AHEAD (next {a.hours:g}h)")
    if not events:
        print("No high-impact US releases in this window.")
    prices = {}
    if events and a.pair:
        from .data import fetch_pair
        for p in a.pair:
            try:
                prices[p] = fetch_pair(p.upper()).hourly[-1][1]
            except Exception as e:  # noqa: BLE001
                errors.append(f"{p}: {e}")
    from .signals import pip_size
    for when, name, size in events:
        hrs = (when - now).total_seconds() / 3600
        et = when.astimezone(ET)
        print(f"{name}: {et:%a %b %d %H:%M} ET (in {hrs:.0f}h). Typical first-hour dollar move "
              f"~{size * 1e4:.0f}bp; big surprises 2-3x that.")
        for i, p in enumerate(a.pair):
            px = prices.get(p)
            if not px:
                continue
            pip = pip_size(p.upper())
            typ = size * px / pip
            line = f"  {p.upper()}: typical ~{typ:.0f} pips, big surprise ~{2 * typ:.0f}-{3 * typ:.0f} pips"
            if i < len(a.stop):
                dist = abs(px - a.stop[i]) / pip
                risk = "a big surprise could reach it" if dist <= 3 * typ else "outside even a big surprise"
                line += f"; your stop is {dist:.0f} pips away ({risk})"
            print(line)
    for e in errors:
        print("warning:", e)


if __name__ == "__main__":
    main()
