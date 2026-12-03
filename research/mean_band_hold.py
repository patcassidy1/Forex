"""How does willingness to hold change the band trigger? Same rule as
mean_band.py (K=2 sd from the 6-month average, exit back at the average),
with hold limits from 20 trading days to 2 years. Reports how often price
got back, net result, and how far trades went against you first.

    python research/mean_band_hold.py
"""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mean_band as mb  # noqa: E402
from week_fade import Market  # noqa: E402

K = 2.0


def run(mk, maxh, steady=None):
    out = []
    for p, b in mk.bars.items():
        c = b.close
        L, M, S, D = mb.stats(mk, p)
        i = mb.N + 800
        while i < len(c) - 2:
            m, sd = M[i], S[i]
            z = (L[i] - m) / sd
            if abs(z) < K or (steady is not None and D[i] / sd > steady):
                i += 1
                continue
            side = -1 if z > 0 else 1
            j, worst = i + 1, 0.0
            while j < min(i + maxh, len(c) - 1) and (L[j] - m) * side < 0:
                worst = min(worst, side * (L[j] - L[i]))
                j += 1
            back = (L[j] - m) * side >= 0
            r = side * (L[j] - L[i]) + mb.cost(mk, p, i, j, side)
            out.append((r, back, worst, j - i, b.dates[i] >= mk.cutoff))
            i = j + 1
    return out


def main():
    mk = Market()
    for label, steady in (("all pairs", None), ("steady 6 months only", 1.0)):
        print(f"\n{label}: K={K} sd from 6-month average, exit at average or hold limit")
        print(f"   {'hold limit':>10s} {'trades':>6s} {'got back':>8s} {'net/trade':>9s} {'out-of-smpl':>11s} "
              f"{'avg hold':>8s} {'avg loser':>9s} {'worst loss':>10s} {'typ. dip first':>14s}")
        for maxh in (20, 40, 60, 120, 250, 500):
            ev = run(mk, maxh, steady)
            r = [e[0] for e in ev]
            los = [x for x in r if x < 0]
            oos = [e[0] for e in ev if e[4]]
            print(f"   {maxh:>8d}d {len(ev):6d} {sum(e[1] for e in ev) / len(ev):8.0%} {100 * st.mean(r):+8.2f}% "
                  f"{100 * st.mean(oos):+10.2f}% {st.mean(e[3] for e in ev):7.0f}d {100 * st.mean(los):+8.2f}% "
                  f"{100 * min(r):+9.1f}% {100 * st.median(e[2] for e in ev):+13.2f}%")


if __name__ == "__main__":
    main()
