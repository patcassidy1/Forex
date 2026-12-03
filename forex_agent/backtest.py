"""Backtest entry/exit rules on ~10 years of daily data, after spread and financing.

    python -m forex_agent.backtest              # all strategies, all configured pairs
    python -m forex_agent.backtest --json out.json

Every trade is measured in R: profit or loss divided by the amount risked
(the stop distance). +1R means you made what you risked; -1R is a full stop-out.
Results are split into an in-sample period (the first 70% of history) and an
out-of-sample period (the last 30%). A rule only "passes" if it was profitable
in both, which guards against rules that just happened to fit the past.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import DataError, _yahoo_chart, spike_mask, split_pair

# ------------------------------------------------------------------ data ---


@dataclass
class Bars:
    pair: str
    dates: list[dt.date]
    open: list[float]
    high: list[float]
    low: list[float]
    close: list[float]


def fetch_bars(pair: str, range_: str = "10y") -> Bars:
    base, quote = split_pair(pair)
    r = _yahoo_chart(f"{base}{quote}=X", range_, "1d")
    q = r["indicators"]["quote"][0]
    rows = []
    for t, o, h, l, c in zip(r["timestamp"], q["open"], q["high"], q["low"], q["close"]):
        if None in (o, h, l, c) or min(o, h, l, c) <= 0 or h < l:
            continue
        # Yahoo FX daily bars occasionally have glitched highs/lows; clamp to open/close.
        h, l = max(h, o, c), min(l, o, c)
        rows.append((dt.datetime.fromtimestamp(t, dt.timezone.utc).date(), o, h, l, c))
    dedup = {}
    for row in rows:
        dedup[row[0]] = row
    rows = sorted(dedup.values())
    for _ in range(3):  # repeat: alternating bad prints can hide each other
        mask = spike_mask([r[4] for r in rows])
        if not any(mask):
            break
        rows = [r for r, bad in zip(rows, mask) if not bad]
    # Highs/lows that are bad prints far outside open/close: clamp to the body.
    rows = [(d, o, h if h / max(o, c) < 1.05 else max(o, c), l if min(o, c) / l < 1.05 else min(o, c), c)
            for d, o, h, l, c in rows]
    if len(rows) < 500:
        raise DataError(f"{pair}: only {len(rows)} daily bars")
    d, o, h, l, c = map(list, zip(*rows))
    return Bars(pair, d, o, h, l, c)


# -------------------------------------------------------- series helpers ---


def sma_s(x, n):
    out, s = [None] * len(x), 0.0
    for i, v in enumerate(x):
        s += v
        if i >= n:
            s -= x[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def rsi_s(x, n=14):
    out = [None] * len(x)
    if len(x) <= n:
        return out
    gains = [max(b - a, 0) for a, b in zip(x, x[1:])]
    losses = [max(a - b, 0) for a, b in zip(x, x[1:])]
    ag, al = sum(gains[:n]) / n, sum(losses[:n]) / n
    for i in range(n, len(x)):
        if i > n:
            ag = (ag * (n - 1) + gains[i - 1]) / n
            al = (al * (n - 1) + losses[i - 1]) / n
        out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def atr_s(h, l, c, n=14):
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]
    out, a = [None] * len(c), None
    for i in range(len(c)):
        if i == n - 1:
            a = sum(tr[:n]) / n
        elif i >= n:
            a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def std_s(x, n):
    out = [None] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1 : i + 1]
        m = sum(w) / n
        out[i] = math.sqrt(sum((v - m) ** 2 for v in w) / (n - 1))
    return out


def rolling_max_prior(x, n):
    """Max of the n values before i (excluding i)."""
    return [max(x[i - n : i]) if i >= n else None for i in range(len(x))]


def rolling_min_prior(x, n):
    return [min(x[i - n : i]) if i >= n else None for i in range(len(x))]


def indicators(b: Bars) -> dict:
    c = b.close
    sd20 = std_s(c, 20)
    sma20 = sma_s(c, 20)
    return {
        "sma20": sma20,
        "sma50": sma_s(c, 50),
        "sma200": sma_s(c, 200),
        "rsi14": rsi_s(c, 14),
        "rsi2": rsi_s(c, 2),
        "atr": atr_s(b.high, b.low, c, 14),
        "bb_lo": [None if m is None else m - 2 * s for m, s in zip(sma20, sd20)],
        "bb_hi": [None if m is None else m + 2 * s for m, s in zip(sma20, sd20)],
        "hi20": rolling_max_prior(c, 20),
        "lo20": rolling_min_prior(c, 20),
        "lo5": rolling_min_prior(c, 5),
        "hi5": rolling_max_prior(c, 5),
    }


# ------------------------------------------------------------ strategies ---
# Each returns +1 (buy), -1 (sell) or 0 for the signal at the close of bar i.


def _trend(ind, i):
    f, s = ind["sma50"][i], ind["sma200"][i]
    if f is None or s is None:
        return 0
    return 1 if f > s else -1


def s_trend_pullback(b, ind, i):
    """Trade with the 50/200-day trend after a short-term dip (RSI(2) extreme)."""
    t, r = _trend(ind, i), ind["rsi2"][i]
    if r is None or t == 0:
        return 0
    if t == 1 and b.close[i] > ind["sma200"][i] and r < 10:
        return 1
    if t == -1 and b.close[i] < ind["sma200"][i] and r > 90:
        return -1
    return 0


def s_breakout_trend(b, ind, i):
    """20-day breakout in the direction of the 50/200-day trend."""
    t, hi, lo = _trend(ind, i), ind["hi20"][i], ind["lo20"][i]
    if hi is None or t == 0:
        return 0
    if t == 1 and b.close[i] > hi:
        return 1
    if t == -1 and b.close[i] < lo:
        return -1
    return 0


def s_golden_cross(b, ind, i):
    """50-day SMA crossing the 200-day."""
    if i == 0:
        return 0
    now, prev = _trend(ind, i), _trend(ind, i - 1)
    return now if prev and now != prev else 0


def s_rsi_reversal(b, ind, i):
    """Counter-trend: RSI(14) recovering from oversold / falling from overbought."""
    r, rp = ind["rsi14"][i], ind["rsi14"][i - 1] if i else None
    if r is None or rp is None:
        return 0
    if rp < 30 <= r:
        return 1
    if rp > 70 >= r:
        return -1
    return 0


def s_bollinger_reversion(b, ind, i):
    """Counter-trend: close outside the 20-day 2-sigma Bollinger band."""
    lo, hi = ind["bb_lo"][i], ind["bb_hi"][i]
    if lo is None:
        return 0
    return 1 if b.close[i] < lo else -1 if b.close[i] > hi else 0


def s_usd_dip_no_stop(b, ind, i):
    """Approximation of your past style: buy USD after a 5-day dip in USD,
    small profit target, no stop-loss."""
    base, quote = split_pair(b.pair)
    lo5, hi5 = ind["lo5"][i], ind["hi5"][i]
    if lo5 is None or "USD" not in (base, quote):
        return 0
    if base == "USD" and b.close[i] < lo5:
        return 1   # USD fell vs quote -> buy pair = buy USD
    if quote == "USD" and b.close[i] > hi5:
        return -1  # USD fell vs base -> sell pair = buy USD
    return 0


STRETCH_EXTREME = 4.0  # ATRs from the 50-day average; tested best (see README)
STRETCH_WATCH = 3.5


def stretch(close, sma50, atr):
    """How far price is from its 50-day average, in multiples of the daily ATR."""
    if sma50 is None or not atr:
        return None
    return (close - sma50) / atr


def s_stretched_reversion(b, ind, i):
    """Fade an extreme: price moves >= 4 ATR from its 50-day average (fresh crossing)."""
    if i == 0:
        return 0
    z = stretch(b.close[i], ind["sma50"][i], ind["atr"][i])
    zp = stretch(b.close[i - 1], ind["sma50"][i - 1], ind["atr"][i - 1])
    if z is None or zp is None:
        return 0
    if z >= STRETCH_EXTREME > zp:
        return -1
    if z <= -STRETCH_EXTREME < zp:
        return 1
    return 0


# name -> (signal fn, stop in ATRs or None for no stop, reward:risk or "mean", max hold days)
# "mean" = take profit when price returns to its 50-day average.
STRATEGIES = {
    "trend_pullback": (s_trend_pullback, 1.5, 1.5, 15),
    "breakout_trend": (s_breakout_trend, 1.5, 2.0, 30),
    "golden_cross": (s_golden_cross, 2.0, 3.0, 90),
    "rsi_reversal": (s_rsi_reversal, 1.5, 1.0, 15),
    "bollinger_reversion": (s_bollinger_reversion, 1.5, 1.0, 15),
    "usd_dip_no_stop": (s_usd_dip_no_stop, None, 0.4, 250),
    "stretched_reversion": (s_stretched_reversion, 1.5, "mean", 20),  # target 0.4 x (1.5 ATR) ~ your 60-pip wins
}

# ------------------------------------------------------------------ costs ---

# Round-trip spread as a fraction of price (forex.com standard account, approximate).
SPREAD = {
    "EUR/USD": 1.2e-4, "GBP/USD": 1.6e-4, "USD/JPY": 1.3e-4, "USD/CAD": 2.0e-4,
    "AUD/USD": 2.0e-4, "USD/CHF": 2.0e-4, "NZD/USD": 2.5e-4, "EUR/GBP": 2.0e-4,
    "EUR/JPY": 2.5e-4, "GBP/JPY": 3.5e-4, "USD/SEK": 4.0e-4, "USD/NOK": 4.0e-4,
    "USD/MXN": 5.0e-4, "USD/HUF": 6.0e-4, "USD/ZAR": 7.0e-4,
}
DEFAULT_SPREAD = 4.0e-4
# Overnight financing, as an annual fraction of position value. Your statements
# show about $380 over ~10 months on roughly $10-20k held, about 3-4% a year.
FINANCING_PER_YEAR = 0.035


@dataclass
class Trade:
    pair: str
    strategy: str
    side: int
    entry_date: str
    exit_date: str
    entry: float
    exit: float
    days: int
    r: float          # net result in R (risk units), after costs
    pct: float        # net result as % of position value
    reason: str       # stop / target / time


def simulate(b: Bars, ind: dict, name: str) -> list[Trade]:
    fn, stop_atr, rr, max_hold = STRATEGIES[name]
    spread = SPREAD.get(b.pair, DEFAULT_SPREAD)
    trades, i, n = [], 200, len(b.close)
    while i < n - 1:
        side = fn(b, ind, i)
        atr = ind["atr"][i]
        if not side or not atr:
            i += 1
            continue
        entry = b.close[i]
        risk = (stop_atr or 1.5) * atr  # R unit; for no-stop rules, 1.5 ATR for comparability
        stop = entry - side * stop_atr * atr if stop_atr else None
        target = None if rr == "mean" else entry + side * rr * risk
        exit_px, reason, j = None, "time", i
        for j in range(i + 1, min(i + 1 + max_hold, n)):
            if rr == "mean":
                target = ind["sma50"][j]
            hit_stop = stop is not None and (b.low[j] <= stop if side == 1 else b.high[j] >= stop)
            hit_tgt = b.high[j] >= target if side == 1 else b.low[j] <= target
            if hit_stop:  # if both on the same day, assume the stop came first (conservative)
                # gap through the stop fills at the open
                gap = b.open[j] < stop if side == 1 else b.open[j] > stop
                exit_px, reason = (b.open[j] if gap else stop), "stop"
                break
            if hit_tgt:
                gap = b.open[j] > target if side == 1 else b.open[j] < target
                exit_px, reason = (b.open[j] if gap else target), "target"
                break
        if exit_px is None:
            exit_px = b.close[j]
        days = (b.dates[j] - b.dates[i]).days
        gross = side * (exit_px - entry)
        cost = entry * (spread + FINANCING_PER_YEAR * days / 365)
        net = gross - cost
        trades.append(Trade(b.pair, name, side, b.dates[i].isoformat(), b.dates[j].isoformat(),
                            entry, exit_px, days, net / risk, 100 * net / entry, reason))
        i = j + 1  # one position at a time per pair per strategy
    return trades


# ---------------------------------------------------------------- metrics ---


def stats(trades: list[Trade]) -> dict:
    if not trades:
        return {"trades": 0}
    rs = [t.r for t in trades]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]
    eq, peak, dd = 0.0, 0.0, 0.0
    for t in sorted(trades, key=lambda t: t.exit_date):
        eq += t.r
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return {
        "trades": len(rs),
        "win_rate": len(wins) / len(rs),
        "avg_win_r": sum(wins) / len(wins) if wins else 0.0,
        "avg_loss_r": sum(losses) / len(losses) if losses else 0.0,
        "expectancy_r": sum(rs) / len(rs),
        "total_r": sum(rs),
        "profit_factor": (sum(wins) / -sum(losses)) if losses and sum(losses) else float("inf"),
        "max_drawdown_r": dd,
        "worst_trade_r": min(rs),
        "avg_days": sum(t.days for t in trades) / len(trades),
    }


def split(trades: list[Trade], cutoff: str):
    return [t for t in trades if t.entry_date < cutoff], [t for t in trades if t.entry_date >= cutoff]


def passes(ins: dict, oos: dict, min_trades=15, min_exp=0.05) -> bool:
    return (ins.get("trades", 0) >= min_trades and oos.get("trades", 0) >= max(5, min_trades // 3)
            and ins["expectancy_r"] >= min_exp and oos["expectancy_r"] >= min_exp
            and oos["profit_factor"] > 1.1)


def run(pairs: list[str], strategies: list[str] | None = None, range_: str = "10y") -> dict:
    strategies = strategies or list(STRATEGIES)
    bars, errors = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for p, res in zip(pairs, pool.map(lambda p: _safe(fetch_bars, p, range_), pairs)):
            (bars if isinstance(res, Bars) else errors)[p] = res
    all_dates = sorted({d for b in bars.values() for d in b.dates})
    cutoff = all_dates[int(len(all_dates) * 0.7)].isoformat() if all_dates else "9999"

    results, trades_all = [], []
    for p, b in bars.items():
        ind = indicators(b)
        for s in strategies:
            tr = simulate(b, ind, s)
            trades_all += tr
            ins, oos = (stats(x) for x in split(tr, cutoff))
            results.append({"pair": p, "strategy": s, "all": stats(tr), "in_sample": ins,
                            "out_of_sample": oos, "passes": passes(ins, oos)})
    by_strategy = {}
    for s in strategies:
        tr = [t for t in trades_all if t.strategy == s]
        ins, oos = (stats(x) for x in split(tr, cutoff))
        by_strategy[s] = {"all": stats(tr), "in_sample": ins, "out_of_sample": oos}
    return {
        "generated": dt.date.today().isoformat(),
        "cutoff": cutoff,
        "start": all_dates[0].isoformat() if all_dates else None,
        "end": all_dates[-1].isoformat() if all_dates else None,
        "by_strategy": by_strategy,
        "by_pair": results,
        "approved": sorted({(r["strategy"], r["pair"]) for r in results if r["passes"]}),
        "errors": {k: str(v) for k, v in errors.items()},
        "trades": [asdict(t) for t in trades_all],
    }


def pair_history(pair: str, strategy: str = "stretched_reversion") -> dict:
    """Track record of one strategy on one pair over ~10 years (for alert context)."""
    b = fetch_bars(pair)
    tr = simulate(b, indicators(b), strategy)
    st = stats(tr)
    st["target_hit_rate"] = (sum(t.reason == "target" for t in tr) / len(tr)) if tr else None
    st["since"] = b.dates[0].year
    return st


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001 - report per-pair failures, keep going
        return e


def render(rep: dict) -> str:
    out = [f"Backtest {rep['start']} to {rep['end']} (out-of-sample from {rep['cutoff']}), after spread + financing", ""]
    out.append("By strategy (all pairs)       trades  win%   avgW   avgL  exp/trade  OOS exp  maxDD  worst")
    for s, v in rep["by_strategy"].items():
        a, o = v["all"], v["out_of_sample"]
        if not a.get("trades"):
            continue
        out.append(f"  {s:<26}{a['trades']:>6}  {a['win_rate']*100:>4.0f}%  {a['avg_win_r']:>+5.2f}  {a['avg_loss_r']:>+5.2f}"
                   f"  {a['expectancy_r']:>+8.3f}R  {o.get('expectancy_r', 0):>+6.3f}R  {a['max_drawdown_r']:>5.1f}R  {a['worst_trade_r']:>+5.1f}R")
    out += ["", "Rules that passed (profitable in-sample AND out-of-sample, enough trades):"]
    passed = [r for r in rep["by_pair"] if r["passes"]]
    for r in sorted(passed, key=lambda r: -r["out_of_sample"]["expectancy_r"]):
        a, o = r["all"], r["out_of_sample"]
        out.append(f"  {r['strategy']:<22} {r['pair']:<8} trades={a['trades']:>3} win={a['win_rate']*100:>3.0f}% "
                   f"exp={a['expectancy_r']:+.2f}R  OOS={o['expectancy_r']:+.2f}R ({o['trades']} trades)  maxDD={a['max_drawdown_r']:.1f}R")
    if not passed:
        out.append("  (none)")
    if rep["errors"]:
        out += ["", "Data errors: " + "; ".join(f"{k}: {v}" for k, v in rep["errors"].items())]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forex_agent.backtest", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.toml")
    ap.add_argument("--strategy", action="append", choices=list(STRATEGIES))
    ap.add_argument("--pair", action="append")
    ap.add_argument("--range", default="10y")
    ap.add_argument("--json", type=Path, help="write full results (including every trade) here")
    ap.add_argument("--approved-out", type=Path, help="write the passing (strategy, pair) list here")
    args = ap.parse_args(argv)
    cfg = tomllib.load(open(args.config, "rb"))
    pairs = [p.upper() for p in (args.pair or cfg.get("trading", {}).get("pairs", []))]
    rep = run(pairs, args.strategy, args.range)
    print(render(rep))
    if args.json:
        args.json.write_text(json.dumps(rep, indent=1, default=str))
    if args.approved_out:
        args.approved_out.write_text(json.dumps({"generated": rep["generated"], "cutoff": rep["cutoff"],
                                                 "approved": rep["approved"]}, indent=1))


if __name__ == "__main__":
    main()
