"""Backtest the carry strategy across cost, threshold and trend-filter settings.

    python research/carry_sweep.py
"""
import math
import statistics as st
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forex_agent.carry import load, run  # noqa: E402


def report(daily, cutoff, label):
    def stats(xs):
        r = [x[1] for x in xs]
        ann = st.mean(r) * 252
        vol = st.pstdev(r) * math.sqrt(252)
        eq = pk = dd = 0.0
        for x in r:
            eq += x
            pk = max(pk, eq)
            dd = min(dd, eq - pk)
        return ann, vol, (ann / vol if vol else 0), dd, st.mean(x[2] for x in xs) * 252, st.mean(x[3] for x in xs) * 252
    a, i, o = stats(daily), stats([x for x in daily if x[0] < cutoff]), stats([x for x in daily if x[0] >= cutoff])
    months = {}
    for d, t, *_ in daily:
        months[(d.year, d.month)] = months.get((d.year, d.month), 0) + t
    worst = min(months.items(), key=lambda kv: kv[1])
    print(f"{label:44} {a[0]:+6.1%}/yr  vol {a[1]:5.1%}  Sharpe {a[2]:+.2f}  maxDD {a[3]:+6.1%}  "
          f"[price {a[4]:+.1%} carry {a[5]:+.1%}]  IS Sharpe {i[2]:+.2f}  OOS Sharpe {o[2]:+.2f} ({o[0]:+.1%}/yr)  "
          f"worst month {worst[0][0]}-{worst[0][1]:02d} {worst[1]:+.1%}")


def main():
    pairs = [p.upper() for p in tomllib.load(open(ROOT / "config.toml", "rb"))["trading"]["pairs"]]
    print(f"Carry backtest on {len(pairs)} pairs, monthly rebalance, 10% vol target per pair / {len(pairs)}\n")
    rates, bars = load(pairs)
    cutoff = None
    for markup in (0.0075, 0.015, 0.025):
        for thr in (0.0, 0.01, 0.02):
            for tf in (False, True):
                daily, pos = run(pairs, rates, bars, markup, thr, tf)
                if cutoff is None:
                    cutoff = daily[int(len(daily) * 0.7)][0]
                    print(f"{daily[0][0]} to {daily[-1][0]}, out-of-sample from {cutoff}\n")
                report(daily, cutoff, f"markup {markup:.2%} | min diff {thr:.0%} | trend filter {'on ' if tf else 'off'}")
        print()
    print("Current carry positions (markup 1.5%, min diff 1%, trend filter on):")
    _, pos = run(pairs, rates, bars, 0.015, 0.01, True)
    for p, v in pos.items():
        if v:
            print(f"  {'BUY ' if v > 0 else 'SELL'} {p}")


if __name__ == "__main__":
    main()
