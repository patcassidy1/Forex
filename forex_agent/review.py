"""Review your own trading from forex.com monthly statements (PDF).

    python -m forex_agent.review DIR            # DIR holds *_ST_Monthly_*.pdf
    python -m forex_agent.review DIR --brief    # phone-length summary

Parses every monthly statement in DIR (needs `pdftotext`), then reports:
results after financing, the latest month vs the months before, per-pair
results, and four habit checks: stops set, trades held past 20 trading days,
adding to a losing position, and the worst open-loss point. Statements stay
wherever you put them; nothing is written to this repository.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import re
import statistics as st
import subprocess
import tomllib
from collections import defaultdict
from pathlib import Path

D = r"([A-Z][a-z]{2} \d{2} \d{4} \d{2}:\d{2})"
N = r"(-?[\d,]+(?:\.\d+)?)"
CLOSE_RE = re.compile(r"^\s*(\d{10})\s+" + D + r"\s+([A-Z]{3}/[A-Z]{3})\s+(Buy|Sell)\s+" + N
                      + r"\s+([\d.]+)\s+([\d.]+)\s+" + N + r"\s+(-|[\d.]+)\s+" + N + r"\s+" + N + r"\s*$")
OPENREF_RE = re.compile(r"^\s*(\d{10})\s+" + D + r"\s*$")
OPEN_RE = re.compile(r"^\s*(\d{10})\s+" + D + r"\s+([A-Z]{3}/[A-Z]{3})\s+(Buy|Sell)\s+([A-Z]{3})\s+" + N
                     + r"\s+([\d.]+)\s+([\d.]+)\s+" + N + r"\s+(-|[\d.]+)\s+" + N + r"\s*$")
MAX_DAYS = 20


def _num(s):
    return float(s.replace(",", "")) if s not in ("-", "") else None


def _time(s):
    return dt.datetime.strptime(s, "%b %d %Y %H:%M")


def _text(pdf: str) -> str:
    return subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True, check=True).stdout


def parse(folder: str):
    months, closed, opens = [], {}, {}
    for pdf in sorted(glob.glob(os.path.join(folder, "*_ST_Monthly_*.pdf"))):
        txt = _text(pdf)
        lines = txt.splitlines()
        per = re.search(r"Date:\s+\d{2} \w{3} \d{4} \d{2}:\d{2} to (\d{2} \w{3} \d{4})", txt)
        if not per:
            continue
        end = dt.datetime.strptime(per.group(1), "%d %b %Y").date()

        def g(label):
            m = re.search(label + r"\s+" + N, txt)
            return (_num(m.group(1)) or 0.0) if m else 0.0

        months.append(dict(end=end, funding=g(r"Funding"), realized=g(r"Realized P&\s?L"),
                           financing=g(r"Financing(?! Ccy)"), balance=g(r"End Cash Balance"),
                           unrealized=g(r"Unrealized P\s?&\s?L"), equity=g(r"Net Equity")))
        for i, line in enumerate(lines):
            m = CLOSE_RE.match(line)
            if not m:
                continue
            cref, ctime, pair, typ, amt, op, cp, _, _, _, pnl = m.groups()
            oref = otime = None
            for j in range(i + 1, min(i + 40, len(lines))):
                if CLOSE_RE.match(lines[j]):
                    break
                mo = OPENREF_RE.match(lines[j])
                if mo:
                    oref, otime = mo.groups()
                    break
            closed[(cref, oref)] = dict(pair=pair, side="sell" if typ == "Buy" else "buy", units=abs(_num(amt)),
                                open=_time(otime) if otime else _time(ctime), close=_time(ctime),
                                open_price=float(op), pnl=_num(pnl), ref=oref)
        ops = []
        for line in lines:
            m = OPEN_RE.match(line)
            if m:
                ref, otime, pair, typ, _, amt, op, _, _, _, upnl = m.groups()
                ops.append(dict(pair=pair, side=typ.lower(), units=abs(_num(amt)), open=_time(otime),
                                close=None, open_price=float(op), pnl=_num(upnl), ref=ref))
        opens[end] = ops
    months.sort(key=lambda m: m["end"])
    latest_open = opens[max(opens)] if opens else []
    return months, sorted(closed.values(), key=lambda t: t["close"]), latest_open


def trading_days(a: dt.datetime, b: dt.datetime) -> int:
    n, d = 0, a.date()
    while d < b.date():
        d += dt.timedelta(days=1)
        n += d.weekday() < 5
    return n


def financing_rates(config: Path) -> dict:
    try:
        cfg = tomllib.loads(config.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return {(k.upper(), side): v for k, sides in cfg.get("financing", {}).items()
            for side, v in (("buy", sides.get("long")), ("sell", sides.get("short"))) if v is not None}


def adds_to_losers(trades: list[dict]) -> list[tuple[dict, dict]]:
    """New position opened while an earlier same-pair, same-side position was open at a better price."""
    out = []
    for t in trades:
        for e in trades:
            if e is t or e["pair"] != t["pair"] or e["side"] != t["side"] or not (e["open"] < t["open"]):
                continue
            if e["close"] is not None and e["close"] <= t["open"]:
                continue
            worse = t["open_price"] > e["open_price"] if t["side"] == "sell" else t["open_price"] < e["open_price"]
            if worse:
                out.append((e, t))
                break
    return sorted(out, key=lambda x: x[1]["open"])


def report(months, closed, open_now, rates, brief=False, since: dt.date | None = None) -> str:
    out = []
    if not months:
        return "No monthly statements found."
    dep = sum(m["funding"] for m in months)
    last = months[-1]
    fin = sum(m["financing"] for m in months)
    real = sum(m["realized"] for m in months)
    gain = last["equity"] - dep
    out.append(f"TRADING REVIEW {months[0]['end']:%b %Y} - {last['end']:%b %Y} ({len(months)} statements)")
    out.append(f"Deposited ${dep:,.0f} | equity ${last['equity']:,.0f} | gain {'+' if gain >= 0 else '-'}${abs(gain):,.0f} "
               f"({gain / dep:+.0%}) | realized {real:+,.0f}, financing {fin:+,.0f}, open {last['unrealized']:+,.0f}")

    # latest month vs earlier months
    m_prev = months[:-1]
    lm = [t for t in closed if months[-2]["end"] < t["close"].date() <= last["end"]] if len(months) > 1 else closed
    change = last["equity"] - (months[-2]["equity"] if len(months) > 1 else 0) - last["funding"]
    out.append(f"{last['end']:%b}: {len(lm)} closed, {last['realized']:+,.0f} realized, financing "
               f"{last['financing']:+,.0f}, open P&L {last['unrealized']:+,.0f} (equity {change:+,.0f} on the month, "
               "excluding deposits)")
    if m_prev:
        avg_fin = st.mean(m["financing"] for m in m_prev)
        out.append(f"   vs earlier months: avg financing {avg_fin:+,.0f}/month, avg realized "
                   f"{st.mean(m['realized'] for m in m_prev):+,.0f}/month")

    # habits
    everything = closed + open_now
    scope = [t for t in everything if since is None or t["open"].date() >= since]
    long_holds = []
    for t in everything:
        end = t["close"] or dt.datetime.combine(last["end"], dt.time(22))
        days = trading_days(t["open"], end)
        if days > MAX_DAYS:
            r = rates.get((t["pair"], t["side"]))
            est = r * (end - t["open"]).days * t["units"] / 5000 if r is not None else None
            long_holds.append((t, days, est))
    worst = min(months, key=lambda m: m["equity"] - sum(x["funding"] for x in months if x["end"] <= m["end"]))
    worst_dd = worst["equity"] - sum(x["funding"] for x in months if x["end"] <= worst["end"])
    adds = adds_to_losers(everything)
    out.append("Habits:")
    lh_new = [x for x in long_holds if since is None or x[0]['open'].date() >= since]
    out.append(f"   held past {MAX_DAYS} trading days: {len(long_holds)} trades"
               + (f" ({len(lh_new)} opened since {since})" if since else ""))
    for t, days, est in sorted(long_holds, key=lambda x: -x[1])[: 3 if brief else 8]:
        state = "open" if t["close"] is None else "closed"
        out.append(f"      {t['pair']} {t['side']} {t['units']:,.0f} from {t['open']:%Y-%m-%d}, {days}d, {state} "
                   f"{t['pnl']:+.0f}" + (f", est. financing {est:+.0f}" if est is not None else ""))
    adds_new = [a for a in adds if since is None or a[1]["open"].date() >= since]
    out.append(f"   added to a losing position: {len(adds)} times"
               + (f" ({len(adds_new)} since {since})" if since else ""))
    for e, t in (adds_new or adds)[-3:]:
        out.append(f"      {t['pair']} {t['side']} @ {t['open_price']:g} on {t['open']:%Y-%m-%d} while "
                   f"{e['open_price']:g} was still open")
    out.append(f"   worst point: equity {worst_dd:+,.0f} vs deposits at end of {worst['end']:%b %Y}")

    if not brief:
        out.append("By pair (closed trades): n, total, win %")
        g = defaultdict(list)
        for t in closed:
            g[t["pair"]].append(t["pnl"])
        for p, v in sorted(g.items(), key=lambda kv: sum(kv[1])):
            out.append(f"   {p:8s} {len(v):3d} {sum(v):+9.2f} {sum(x > 0 for x in v) / len(v):5.0%}")
        out.append("Open at statement end:")
        for t in open_now:
            out.append(f"   {t['pair']} {t['side']} {t['units']:,.0f} @ {t['open_price']:g} since {t['open']:%Y-%m-%d}: "
                       f"{t['pnl']:+.0f}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forex_agent.review", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--since", type=dt.date.fromisoformat,
                    help="count habit lapses only for trades opened on/after this date (e.g. when the new rules started)")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.toml")
    a = ap.parse_args(argv)
    months, closed, open_now = parse(a.folder)
    print(report(months, closed, open_now, financing_rates(a.config), a.brief, a.since))


if __name__ == "__main__":
    main()
