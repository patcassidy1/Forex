"""Outlier report: how unusual is each pair's current move, and what happened
after similar moves on that pair before?

    python -m forex_agent.outliers
    python -m forex_agent.outliers --pair USD/SEK

Measures, all in units of the pair's normal daily range (14-day ATR) so pairs
are comparable:
  day    = today's move so far
  week   = move over the last 5 trading days
  50d    = distance from the 50-day average ("stretched")
History: for each pair, every past day where the 50-day distance was at least
as extreme (same direction), skipping overlapping days. Shows the average move
over the next 5 and 20 days toward the average (after spread), and how often
price got back to the 50-day average within 20 days.
"""

from __future__ import annotations

import argparse
import math
import statistics as st
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import backtest as bt
from .signals import pip_size

ROOT = Path(__file__).resolve().parent.parent


def analyze(pair: str) -> dict:
    b = bt.fetch_bars(pair, "10y")
    ind = bt.indicators(b)
    c, atr, sma = b.close, ind["atr"], ind["sma50"]
    i = len(c) - 1
    a = atr[i - 1] or atr[i]
    pip = pip_size(pair)
    day = (c[i] - c[i - 1]) / a
    week = (c[i] - c[i - 5]) / a
    stretch = (c[i] - sma[i]) / a if sma[i] else 0.0

    # Past episodes at least this stretched, same side, non-overlapping (20-day gap).
    level = abs(stretch)
    sign = 1 if stretch > 0 else -1
    spread = bt.SPREAD.get(pair, bt.DEFAULT_SPREAD)
    fwd5, fwd20, back = [], [], 0
    k, last = 60, -999
    while k < i - 20:
        if atr[k] and sma[k]:
            s = (c[k] - sma[k]) / atr[k]
            if s * sign >= max(level, 1.0) and k - last > 20:
                last = k
                # return of betting on a move back toward the average
                fwd5.append(-sign * math.log(c[k + 5] / c[k]) - spread)
                fwd20.append(-sign * math.log(c[k + 20] / c[k]) - spread)
                if any((c[j] - sma[j]) * sign <= 0 for j in range(k + 1, k + 21)):
                    back += 1
        k += 1
    n = len(fwd20)
    return {
        "pair": pair, "price": c[i], "date": b.dates[i],
        "day_pips": (c[i] - c[i - 1]) / pip, "day": day,
        "week_pips": (c[i] - c[i - 5]) / pip, "week": week,
        "stretch": stretch, "sma50": sma[i], "atr_pips": a / pip,
        "n": n,
        "fwd5": st.mean(fwd5) * 100 if n else None,
        "fwd20": st.mean(fwd20) * 100 if n else None,
        "win20": sum(x > 0 for x in fwd20) / n if n else None,
        "back": back / n if n else None,
    }


def render(rows: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: -abs(r["stretch"]))
    out = ["Pair      Price      Today (pips, x normal)   5 days (pips, x)      From 50d avg   "
           "| After similar stretch on this pair: count, next 5d / 20d toward avg, win, got back"]
    for r in rows:
        flag = "  <<" if abs(r["stretch"]) >= 3.5 or abs(r["day"]) >= 2 or abs(r["week"]) >= 3.5 else ""
        hist = (f"{r['n']:3d}  {r['fwd5']:+.2f}% / {r['fwd20']:+.2f}%  {r['win20']:.0%}  {r['back']:.0%}"
                if r["n"] else "  -  (never this stretched)")
        out.append(
            f"{r['pair']:8s} {r['price']:10.5g}  {r['day_pips']:+7.0f} ({r['day']:+.1f}x)        "
            f"{r['week_pips']:+7.0f} ({r['week']:+.1f}x)      {r['stretch']:+.1f}x        | {hist}{flag}")
    out.append("")
    out.append("x = multiples of the pair's normal daily range (14-day ATR). '<<' marks an outlier "
               "(50d >= 3.5x, day >= 2x or week >= 3.5x).")
    out.append("History is the result of betting on a move back toward the 50-day average, after spread "
               "(not financing). Small counts are anecdotes, not evidence.")
    return "\n".join(out)


def is_outlier(r: dict) -> bool:
    return abs(r["stretch"]) >= 3.5 or abs(r["day"]) >= 2 or abs(r["week"]) >= 3.5


def render_brief(rows: list[dict]) -> str:
    """One line per outlier, for phone notifications."""
    rows = sorted((r for r in rows if is_outlier(r)), key=lambda r: -abs(r["stretch"]))
    if not rows:
        return "No outliers."
    lines = []
    for r in rows:
        side = "above" if r["stretch"] > 0 else "below"
        hist = (f"past {r['n']}: pullback bet won {r['win20']:.0%} over 20d, avg {r['fwd20']:+.2f}%"
                if r["n"] else "never this stretched before")
        lines.append(f"{r['pair']} {abs(r['stretch']):.1f}x {side} 50d avg "
                     f"(today {r['day']:+.1f}x, 5d {r['week']:+.1f}x) | {hist}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append")
    ap.add_argument("--brief", action="store_true", help="only outliers, one line each")
    args = ap.parse_args(argv)
    cfg = tomllib.loads((ROOT / "config.toml").read_text())
    pairs = args.pair or cfg["trading"]["pairs"]
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(analyze, pairs))
    if args.brief:
        print(f"OUTLIERS (as of {max(r['date'] for r in rows)}; x = normal daily ranges)")
        print(render_brief(rows))
        return
    print(f"Outlier report, prices as of {max(r['date'] for r in rows)}\n")
    print(render(rows))


if __name__ == "__main__":
    main()
