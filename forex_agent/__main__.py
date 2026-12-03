"""Run a market check: python -m forex_agent [--config config.toml] [--json] [--snapshot]"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import DataError, PairData, fetch_pair, split_pair
from .signals import (
    DEFAULT_PLAN,
    DEFAULT_TRADING,
    Alert,
    conversion_alerts,
    conversion_snapshot,
    trading_alerts,
    trade_plan,
    trend_bias,
)
from . import indicators as ind
from .backtest import pair_history
from .signals import pip_size

BIG_WEEK_HISTORY = ("backtest 2010-2026, 15 pairs: 185 setups, +0.41% avg per trade after costs with this stop "
                    "(+0.42% before Oct 2021, +0.39% after); worst -4.7% (Mar 2020). Weaker on 4x+ weeks.")

DISCLAIMER = "Informational signals only, not financial advice. Rules are mechanical and can be wrong."


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def conversion_pair(cfg: dict, watched: list[str]) -> str:
    if cfg.get("pair"):
        return cfg["pair"].upper()
    have, want = cfg["have"].upper(), cfg["want"].upper()
    for pair in watched:
        if set(split_pair(pair)) == {have, want}:
            return pair.upper()
    return f"{want}/{have}"


def run(config: dict, now: int, window_hours: float) -> dict:
    settings = config.get("settings", {})
    trading = config.get("trading", {})
    params = {**DEFAULT_TRADING, **trading.get("params", {})}
    trade_pairs = [p.upper() for p in trading.get("pairs", [])]
    conversions = config.get("conversions", [])
    conv_pairs = {id(c): conversion_pair(c, trade_pairs) for c in conversions}
    all_pairs = list(dict.fromkeys(trade_pairs + list(conv_pairs.values())))
    window_s = int(window_hours * 3600)

    data: dict[str, PairData] = {}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for pair, result in zip(all_pairs, pool.map(_safe_fetch, all_pairs)):
            if isinstance(result, PairData):
                data[pair] = result
            else:
                errors[pair] = result

    alerts: list[Alert] = []
    snapshot = []
    for pair in trade_pairs:
        if pair not in data:
            continue
        d = data[pair]
        alerts += trading_alerts(d, now, window_s, params)
        daily, hourly = d.daily_as_of(now), d.hourly_as_of(now)
        bias, n = trend_bias(daily, hourly, params)
        prev_close = daily[-2] if len(daily) > 1 else None
        snapshot.append({
            "pair": pair,
            "price": daily[-1] if daily else None,
            "change_pct": (daily[-1] / prev_close - 1) * 100 if prev_close else None,
            "rsi": ind.rsi(daily, params["rsi_period"]),
            "trend": f"{bias:+d}/{n}",
            "source": d.source,
        })

    plan_cfg = {**DEFAULT_PLAN, **config.get("trade_plan", {})}
    prices = {p: d.price_at(now) for p, d in data.items() if d.price_at(now)}
    financing = {k.upper(): v for k, v in config.get("financing", {}).items()}
    notify_rules = set(settings.get("notify_rules", ["stretched"]))
    min_strength = settings.get("min_trading_strength", 2)
    for a in alerts:
        d = data[a.pair]
        cfg = {**plan_cfg, "stop_atr": 2.0} if a.rule == "big_week" else plan_cfg
        a.plan = trade_plan(a.pair, a.direction, prices.get(a.pair),
                            d.atr(now, plan_cfg["atr_period"]), cfg, prices)
        if not a.plan:
            continue
        if a.rule == "stretched":
            # Take profit when price gets back to its 50-day average.
            avg = ind.sma(d.daily_as_of(now), 50)
            if avg:
                a.plan["target"] = avg
                a.plan["target_pips"] = round(abs(avg - a.plan["entry"]) / pip_size(a.pair))
            if a.strength >= min_strength:
                try:
                    a.history = pair_history(a.pair)
                except Exception as e:  # noqa: BLE001 - history is context, not essential
                    a.history = {"error": str(e)}
        if a.rule == "big_week":
            # Tested exit: close after 5 trading days; 2x ATR stop for crash protection.
            a.plan["target"] = None
            a.plan["exit"] = "close after 5 trading days"
            a.history = {"note": BIG_WEEK_HISTORY}
        fin = financing.get(a.pair, {})
        per_day = fin.get("long" if a.plan["side"] == "buy" else "short")
        if per_day is not None:
            a.plan["financing_per_day"] = per_day

    conv_snapshot = []
    for c in conversions:
        pair = conv_pairs[id(c)]
        if pair not in data:
            continue
        alerts += conversion_alerts(data[pair], c, now, window_s)
        conv_snapshot.append(conversion_snapshot(data[pair], c, now))

    notify = [a for a in alerts if a.category == "conversion"
              or (a.rule in notify_rules and a.strength >= min_strength)]
    minor = [a for a in alerts if a not in notify]
    order = lambda a: (a.category != "conversion", -a.strength, a.pair)
    return {
        "checked_at": dt.datetime.fromtimestamp(now, dt.timezone.utc).isoformat(timespec="minutes"),
        "window_hours": window_hours,
        "alerts": [a.to_dict() for a in sorted(notify, key=order)],
        "minor_signals": [a.to_dict() for a in sorted(minor, key=order)],
        "snapshot": snapshot,
        "conversions": conv_snapshot,
        "errors": errors,
        "disclaimer": DISCLAIMER,
    }


def _safe_fetch(pair: str):
    try:
        return fetch_pair(pair)
    except (DataError, ValueError) as e:
        return str(e)


def _fmt(v, digits=4):
    return "-" if v is None else f"{v:.{digits}f}"


def render_plan(p: dict) -> str:
    f = lambda v: f"{v:.{p['digits']}f}"
    txt = f"-> {p['side'].upper()} idea: entry ~{f(p['entry'])} | stop {f(p['stop'])} ({p['stop_pips']} pips)"
    if p.get("target") is not None:
        txt += f" | target {f(p['target'])} ({p['target_pips']} pips)"
    if p.get("exit"):
        txt += f" | exit: {p['exit']}"
    if "financing_per_day" in p:
        fpd = p["financing_per_day"]
        txt += f" | financing ~{'+' if fpd >= 0 else '-'}${abs(fpd):.2f}/night per 5k units"
    if "units" in p:
        txt += (f" | size {p['units']:,} units risks ~${p['units'] * p['min_lot_risk'] / 1000:,.0f}"
                if p["units"] > 0 else
                f" | stop too wide for ${p['risk_amount']:,.0f} risk (1,000 units, the minimum, risks "
                f"~${p['min_lot_risk']:,.0f}); skip it")
    return txt


def render_text(report: dict, show_snapshot: bool) -> str:
    out = [f"Forex check {report['checked_at']} (events in the last {report['window_hours']:g}h)", ""]
    if report["alerts"]:
        out.append(f"ALERTS ({len(report['alerts'])})")
        for a in report["alerts"]:
            stars = "*" * a["strength"]
            out.append(f"  [{stars:<3}] {a['pair']:<8} {a['direction']:<9} {a['message']}")
            if a.get("plan"):
                out.append("        " + render_plan(a["plan"]))
            h = a.get("history")
            if h and h.get("note"):
                out.append(f"        {h['note']}")
            if h and h.get("trades"):
                out.append(f"        history on {a['pair']} since {h['since']}: {h['trades']} setups, "
                           f"{h['target_hit_rate']:.0%} got back to the average, win rate {h['win_rate']:.0%}, "
                           f"avg {h['expectancy_r']:+.2f}R per trade, worst {h['worst_trade_r']:+.1f}R")
    else:
        out.append("No alerts.")
    if report["minor_signals"]:
        out += ["", "Minor signals"]
        for a in report["minor_signals"]:
            out.append(f"  {a['pair']:<8} {a['direction']:<9} {a['message']}")
    if show_snapshot:
        out += ["", "Pair      Price        Day %    RSI   Trend  Source"]
        for s in report["snapshot"]:
            chg = "-" if s["change_pct"] is None else f"{s['change_pct']:+.2f}%"
            out.append(f"  {s['pair']:<8}{_fmt(s['price']):>10}  {chg:>8}  {_fmt(s['rsi'], 0):>4}   {s['trend']:>5}  {s['source']}")
        out += ["", "Conversions (higher = better for you)"]
        for c in report["conversions"]:
            pct = "-" if c["percentile"] is None else f"{c['percentile']:.0f}th pct"
            out.append(
                f"  {c['name']:<20} 1 {c['have']} = {_fmt(c['rate'])} {c['want']}  ({pct}; "
                f"range {_fmt(c['lookback_low'])}-{_fmt(c['lookback_high'])}"
                + (f"; target {c['target']}" if c["target"] is not None else "") + ")"
            )
    if report["errors"]:
        out += ["", "Data errors"] + [f"  {p}: {e}" for p, e in report["errors"].items()]
    out += ["", report["disclaimer"]]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forex_agent", description=__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.toml")
    ap.add_argument("--window-hours", type=float, help="override settings.window_hours")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--snapshot", action="store_true", help="also show current levels for every pair")
    ap.add_argument("--now", help="evaluate as of this UTC time (ISO 8601) instead of now")
    ap.add_argument("--risk-usd", type=float, help="size trade ideas to lose about this much at the stop")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    if args.risk_usd:
        config.setdefault("trade_plan", {})["risk_amount"] = args.risk_usd
    window = args.window_hours or config.get("settings", {}).get("window_hours", 4)
    now = int(dt.datetime.fromisoformat(args.now).replace(tzinfo=dt.timezone.utc).timestamp()) if args.now else int(time.time())
    report = run(config, now, window)
    print(json.dumps(report, indent=2) if args.json else render_text(report, args.snapshot))
    return 2 if report["errors"] and not report["snapshot"] else 0


if __name__ == "__main__":
    sys.exit(main())
