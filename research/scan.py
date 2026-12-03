import sys, pickle, math, datetime as dt, statistics as st, collections as C
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from forex_agent import backtest as bt
from forex_agent.data import split_pair
X = pickle.load(open(sys.argv[1], "rb")); H, D = X["H"], X["D"]
UTC = dt.timezone.utc
def usd_sign(p):
    b, q = split_pair(p); return 1 if b == "USD" else -1 if q == "USD" else 0

# ---------- results collection: list of (pair, date, net_return_fraction, gross)
def summarize(name, trades, split_date):
    if not trades: print(f"{name:42} no trades"); return
    net = [t[2] for t in trades]; gross = [t[3] for t in trades]
    ins = [t[2] for t in trades if t[1] < split_date]; oos = [t[2] for t in trades if t[1] >= split_date]
    def tstat(x): return (st.mean(x) / (st.stdev(x) / math.sqrt(len(x)))) if len(x) > 2 and st.stdev(x) > 0 else 0
    pp = C.defaultdict(list)
    for t in trades:
        if t[1] >= split_date: pp[t[0]].append(t[2])
    pos = sum(1 for v in pp.values() if sum(v) > 0)
    print(f"{name:42} n={len(net):5}  gross={1e4*st.mean(gross):+6.2f}bp  net={1e4*st.mean(net):+6.2f}bp  "
          f"IS={1e4*st.mean(ins) if ins else 0:+6.2f}bp (t={tstat(ins):+.1f})  OOS={1e4*st.mean(oos) if oos else 0:+6.2f}bp (t={tstat(oos):+.1f})  pairs+OOS={pos}/{len(pp)}")

# ---------- hourly helpers: per pair, dict day -> list of (hour, o,h,l,c)
def by_day(rows):
    d = C.defaultdict(dict)
    for t, o, h, l, c in rows:
        x = dt.datetime.fromtimestamp(t, UTC)
        if x.minute == 0: d[x.date()][x.hour] = (o, h, l, c)
    return d
HD = {p: by_day(r) for p, r in H.items()}
hdays = sorted({d for v in HD.values() for d in v}); HSPLIT = hdays[int(len(hdays) * 0.7)]
print(f"Hourly data {hdays[0]} to {hdays[-1]}, out-of-sample from {HSPLIT}")

def window_ret(day, a, b):
    """open of hour a to close of hour b-1"""
    if a in day and (b - 1) in day: return day[a][0], day[b - 1][3]
    return None

# I1 London-open breakout of the Asian range (00-07 UTC), trade 07-16, exit 20 UTC, stop at other side
def london_breakout(fade=False):
    out = []
    for p, days in HD.items():
        sp = bt.SPREAD.get(p, 4e-4)
        for d, day in days.items():
            if d.weekday() > 4 or not all(h in day for h in range(0, 7)): continue
            hi = max(day[h][1] for h in range(7)); lo = min(day[h][2] for h in range(7))
            if hi <= lo: continue
            side = entry = stop = None; ex = None
            for h in range(7, 20):
                if h not in day: continue
                o, hh, ll, c = day[h]
                if side is None and h < 16:
                    up, dn = hh > hi, ll < lo
                    if up and dn: break
                    if up: side, entry, stop = 1, hi, lo
                    elif dn: side, entry, stop = -1, lo, hi
                    if fade and side: side, stop = -side, (entry + (entry - stop))  # fade: stop one range beyond
                    continue
                if side:
                    if (side == 1 and ll <= stop) or (side == -1 and hh >= stop): ex = stop; break
                    ex = c
            if side and ex:
                g = side * math.log(ex / entry); out.append((p, d, g - sp, g))
    return out

# I2 first-hour momentum: 07-08 UTC direction, hold 08->16 UTC
def first_hour(rev=False):
    out = []
    for p, days in HD.items():
        sp = bt.SPREAD.get(p, 4e-4)
        for d, day in days.items():
            if d.weekday() > 4: continue
            a = window_ret(day, 7, 8); b = window_ret(day, 8, 16)
            if not a or not b or a[1] == a[0]: continue
            s = (1 if a[1] > a[0] else -1) * (-1 if rev else 1)
            g = s * math.log(b[1] / b[0]); out.append((p, d, g - sp, g))
    return out

# I3 Asian session direction predicts London session
def asia_to_london(rev=False):
    out = []
    for p, days in HD.items():
        sp = bt.SPREAD.get(p, 4e-4)
        for d, day in days.items():
            if d.weekday() > 4: continue
            a = window_ret(day, 0, 7); b = window_ret(day, 7, 16)
            if not a or not b or a[1] == a[0]: continue
            s = (1 if a[1] > a[0] else -1) * (-1 if rev else 1)
            g = s * math.log(b[1] / b[0]); out.append((p, d, g - sp, g))
    return out

# I4 time-of-day USD drift: buy USD during a fixed window every day
def usd_window(a, b):
    out = []
    for p, days in HD.items():
        s = usd_sign(p)
        if not s: continue
        sp = bt.SPREAD.get(p, 4e-4)
        for d, day in days.items():
            if d.weekday() > 4: continue
            w = window_ret(day, a, b)
            if w: g = s * math.log(w[1] / w[0]); out.append((p, d, g - sp, g))
    return out

# I5 hour-of-day persistence: does an hour's average direction in-sample repeat out-of-sample?
def hour_persistence():
    cells = C.defaultdict(lambda: [[], []])
    for p, days in HD.items():
        for d, day in days.items():
            for h, (o, hh, ll, c) in day.items():
                cells[(p, h)][d >= HSPLIT].append(math.log(c / o))
    xs, ys = [], []
    for k, (a, b) in cells.items():
        if len(a) > 200 and len(b) > 80: xs.append(st.mean(a)); ys.append(st.mean(b))
    mx, my = st.mean(xs), st.mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)); r = cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    # trade the 20 strongest in-sample cells OOS
    ranked = sorted(((abs(st.mean(a) / (st.stdev(a) / math.sqrt(len(a)))), k) for k, (a, b) in cells.items() if len(a) > 200), reverse=True)[:20]
    res = []
    for _, k in ranked:
        a, b = cells[k]; s = 1 if st.mean(a) > 0 else -1; sp = bt.SPREAD.get(k[0], 4e-4)
        res.append((k, 1e4 * st.mean(a) * s, 1e4 * (st.mean(b) * s - sp)))
    return r, res

print("\n=== DAY-TRADING PATTERNS (hourly, after spread) ===")
summarize("London breakout of Asian range", london_breakout(), HSPLIT)
summarize("London breakout FADE", london_breakout(fade=True), HSPLIT)
summarize("First hour (07-08 UTC) momentum -> 08-16", first_hour(), HSPLIT)
summarize("First hour reversal", first_hour(rev=True), HSPLIT)
summarize("Asia direction -> London continues", asia_to_london(), HSPLIT)
summarize("Asia direction -> London reverses", asia_to_london(rev=True), HSPLIT)
for a, b, lbl in ((0, 7, "Asia"), (7, 12, "London morning"), (12, 17, "London/NY overlap"), (17, 22, "NY afternoon"), (20, 24, "late NY")):
    summarize(f"Buy USD every day {a:02d}-{b:02d} UTC ({lbl})", usd_window(a, b), HSPLIT)
r, res = hour_persistence()
print(f"\nHour-of-day persistence: correlation of in-sample vs out-of-sample hourly averages = {r:+.2f}")
print("  20 strongest in-sample hour effects, traded out-of-sample (bp per trade, after spread):")
print("  " + ", ".join(f"{k[0]} {k[1]:02d}h: IS {i:+.1f} -> OOS {o:+.1f}" for k, i, o in res[:20]))

# ---------- daily patterns, 10y
dd = sorted({d for b in D.values() for d in b.dates}); DSPLIT = dd[int(len(dd) * 0.7)]
print(f"\n=== WEEK-TRADING PATTERNS (daily, {dd[0]} to {dd[-1]}, OOS from {DSPLIT}, after spread + financing) ===")
FIN = bt.FINANCING_PER_YEAR
def daily_trades(rule, hold=1):
    out = []
    for p, b in D.items():
        sp = bt.SPREAD.get(p, 4e-4); c = b.close
        for i in range(25, len(c) - hold):
            s = rule(p, b, i)
            if not s: continue
            g = s * math.log(c[i + hold] / c[i]); days = (b.dates[i + hold] - b.dates[i]).days
            out.append((p, b.dates[i], g - sp - FIN * days / 365, g))
    return out
for wd, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri")):
    # signal at close of previous day -> hold through weekday wd; buy USD
    summarize(f"Buy USD for {name} (close-to-close)", daily_trades(lambda p, b, i, wd=wd: usd_sign(p) if b.dates[i + 1].weekday() == wd else 0), DSPLIT)
def month_end(p, b, i):
    d0, d1 = b.dates[i], b.dates[i + 1]
    # last 3 trading days of month: enter 4 days before month end approx
    nxt = [x for x in b.dates[i + 1:i + 5]]
    return usd_sign(p) if len(nxt) == 4 and nxt[2].month == d0.month and nxt[3].month != d0.month else 0
summarize("Buy USD into month-end (3 days)", daily_trades(month_end, hold=3), DSPLIT)
summarize("Sell USD first 3 days of month", daily_trades(lambda p, b, i: -usd_sign(p) if b.dates[i + 1].month != b.dates[i].month else 0, hold=3), DSPLIT)
def week_mom(p, b, i, rev=False):
    if b.dates[i].weekday() != 4 or i < 6: return 0
    r = math.log(b.close[i] / b.close[i - 5]); s = 1 if r > 0 else -1
    return -s if rev else s
summarize("Weekly momentum (last week -> next week)", daily_trades(week_mom, hold=5), DSPLIT)
summarize("Weekly reversal", daily_trades(lambda p, b, i: week_mom(p, b, i, True), hold=5), DSPLIT)
def streak(p, b, i, n=3, rev=True):
    c = b.close; ups = all(c[i - k] > c[i - k - 1] for k in range(n)); dns = all(c[i - k] < c[i - k - 1] for k in range(n))
    s = 1 if ups else -1 if dns else 0
    return -s if rev else s
summarize("3-day streak -> fade next day", daily_trades(streak), DSPLIT)
summarize("3-day streak -> continue next day", daily_trades(lambda p, b, i: streak(p, b, i, rev=False)), DSPLIT)
summarize("4-day streak -> fade over 3 days", daily_trades(lambda p, b, i: streak(p, b, i, n=4), hold=3), DSPLIT)
def gap(p, b, i):
    # Monday open vs Friday close gap > 0.3 ATR -> fade over Monday (enter Monday open approx = use open)
    return 0
out = []
for p, b in D.items():
    sp = bt.SPREAD.get(p, 4e-4); ind = bt.atr_s(b.high, b.low, b.close)
    for i in range(20, len(b.close)):
        if b.dates[i].weekday() != 0 or not ind[i - 1]: continue
        g0 = b.open[i] - b.close[i - 1]
        if abs(g0) < 0.3 * ind[i - 1]: continue
        s = -1 if g0 > 0 else 1; g = s * math.log(b.close[i] / b.open[i]); out.append((p, b.dates[i], g - sp, g))
summarize("Monday gap > 0.3 ATR -> fade on Monday", out, DSPLIT)
def big_day(p, b, i, rev=True):
    a = bt.atr_s(b.high, b.low, b.close) if False else None
    return 0
out = []
for p, b in D.items():
    sp = bt.SPREAD.get(p, 4e-4); a = bt.atr_s(b.high, b.low, b.close)
    for i in range(20, len(b.close) - 1):
        if not a[i - 1]: continue
        mv = b.close[i] - b.close[i - 1]
        if abs(mv) < 2 * a[i - 1]: continue
        s = -1 if mv > 0 else 1; g = s * math.log(b.close[i + 1] / b.close[i]); out.append((p, b.dates[i], g - sp - FIN / 365, g))
summarize("Day move > 2 ATR -> fade next day", out, DSPLIT)
