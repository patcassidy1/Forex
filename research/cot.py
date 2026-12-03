"""Does CFTC futures positioning predict currency moves?

    python research/cot.py            # fetch (cached) and run every test
    python research/cot.py --refresh  # re-download CFTC data

Positioning comes from the CFTC Commitments of Traders reports (CME currency
futures, quoted as foreign currency vs USD):
  * legacy "non-commercial" traders (speculators), 2006 onward
  * TFF "leveraged funds" (hedge funds / CTAs) and "asset managers", 2006 onward
Measure = net long / open interest, ranked against the prior 156 weeks (3 years).

Timing: a report reflects Tuesday positions and is published Friday 15:30 ET.
Trades enter at the close of the first trading day after that Friday (Monday),
so no test uses information before it was public.

Costs: forex.com spread on every entry/exit, plus carry. Holding a currency
earns its rate differential minus a 1.5%/yr broker markup (OECD 3-month rates
from forex_agent/rates_cache.json, lagged a month). Results are in % of
position value and in volatility-normalized units.

Each rule is checked in-sample (first 70% of dates) and out-of-sample (last
30%), and against random entries with the same pairs, sides and hold lengths.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import statistics as st
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forex_agent import backtest as bt  # noqa: E402
from forex_agent import carry  # noqa: E402
from forex_agent.data import split_pair  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cot_cache.json"

# CME contract code -> (currency, pair traded at forex.com)
CONTRACTS = {
    "099741": ("EUR", "EUR/USD"), "096742": ("GBP", "GBP/USD"), "097741": ("JPY", "USD/JPY"),
    "090741": ("CAD", "USD/CAD"), "232741": ("AUD", "AUD/USD"), "092741": ("CHF", "USD/CHF"),
    "112741": ("NZD", "NZD/USD"), "095741": ("MXN", "USD/MXN"), "122741": ("ZAR", "USD/ZAR"),
}
LEGACY = "6dca-aqww"
TFF = "gpe5-46if"
LOOKBACK = 156  # weeks for the percentile rank
MARKUP = 0.015  # forex.com financing markup per year (see forex_agent/carry.py)


def _soql(dataset: str, code: str, fields: str) -> list[dict]:
    q = urllib.parse.urlencode({
        "$select": fields, "$limit": 5000, "$order": "report_date_as_yyyy_mm_dd",
        "$where": f"cftc_contract_market_code='{code}' AND report_date_as_yyyy_mm_dd >= '2004-01-01'",
    })
    url = f"https://publicreporting.cftc.gov/resource/{dataset}.json?{q}"
    r = subprocess.run(["curl", "-sf", "-m", "120", url], capture_output=True, text=True, timeout=150)
    if r.returncode:
        raise RuntimeError(f"CFTC {dataset} {code}: curl exit {r.returncode}")
    return json.loads(r.stdout)


def fetch_cot() -> dict:
    """{ccy: {date_iso: {"spec": x, "lev": x, "am": x}}}, each = net long / open interest."""
    out: dict = {}

    def one(code):
        ccy, _ = CONTRACTS[code]
        rows = {}
        for r in _soql(LEGACY, code, "report_date_as_yyyy_mm_dd,open_interest_all,"
                       "noncomm_positions_long_all,noncomm_positions_short_all"):
            oi = float(r["open_interest_all"]) or math.nan
            rows.setdefault(r["report_date_as_yyyy_mm_dd"][:10], {})["spec"] = (
                float(r["noncomm_positions_long_all"]) - float(r["noncomm_positions_short_all"])) / oi
        for r in _soql(TFF, code, "report_date_as_yyyy_mm_dd,open_interest_all,"
                       "lev_money_positions_long,lev_money_positions_short,"
                       "asset_mgr_positions_long,asset_mgr_positions_short"):
            oi = float(r["open_interest_all"]) or math.nan
            d = rows.setdefault(r["report_date_as_yyyy_mm_dd"][:10], {})
            d["lev"] = (float(r["lev_money_positions_long"]) - float(r["lev_money_positions_short"])) / oi
            d["am"] = (float(r["asset_mgr_positions_long"]) - float(r["asset_mgr_positions_short"])) / oi
        return ccy, rows

    for code in CONTRACTS:  # serial: be polite to the API
        ccy, rows = one(code)
        out[ccy] = rows
    return out


def load_cot(refresh: bool = False) -> dict:
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    data = fetch_cot()
    CACHE.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True))
    return data


# ------------------------------------------------------------- signals ---

def pct_rank(hist: list[float], x: float) -> float:
    return sum(h < x for h in hist) / len(hist)


def weekly_panel(cot_ccy: dict, measure: str):
    """[(report_date, value, pct_rank_vs_prior_156w, change_4w)] for one currency."""
    dates = sorted(d for d, v in cot_ccy.items() if measure in v and not math.isnan(v[measure]))
    vals = [cot_ccy[d][measure] for d in dates]
    out = []
    for i, d in enumerate(dates):
        if i < LOOKBACK:
            continue
        out.append((dt.date.fromisoformat(d), vals[i], pct_rank(vals[i - LOOKBACK:i], vals[i]),
                    vals[i] - vals[i - 4]))
    return out


def entry_index(dates: list[dt.date], report: dt.date) -> int | None:
    """First trading day strictly after the Friday release (report Tuesday + 3 days)."""
    release = report + dt.timedelta(days=3)
    lo, hi = 0, len(dates)
    while lo < hi:
        mid = (lo + hi) // 2
        if dates[mid] <= release:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(dates) else None


# --------------------------------------------------------- trade engine ---

class Pricer:
    def __init__(self, bars, rates):
        self.bars, self.rates = bars, rates
        self.vol = {}
        for p, b in bars.items():
            r = [math.log(b.close[i] / b.close[i - 1]) for i in range(1, len(b.close))]
            # trailing 60-day daily vol at each index (r[i-1] is the move into day i)
            v = [math.nan] * len(b.close)
            for i in range(61, len(b.close)):
                v[i] = st.pstdev(r[i - 61:i - 1])
            self.vol[p] = v

    def trade(self, pair: str, side: int, i: int, weeks: int):
        """Net % return and vol-normalized return of holding `side` (+1 long the
        pair's base) from close i for `weeks` weeks. side is in pair terms."""
        b = self.bars[pair]
        j = min(i + 5 * weeks, len(b.close) - 1)
        if j <= i or math.isnan(self.vol[pair][i]):
            return None
        price = side * math.log(b.close[j] / b.close[i])
        base, quote = split_pair(pair)
        days = (b.dates[j] - b.dates[i]).days
        d = b.dates[i]
        rb, rq = carry.rate_on(self.rates[base], d.year, d.month), carry.rate_on(self.rates[quote], d.year, d.month)
        carry_part = (side * (rb - rq) - MARKUP) * days / 365 if rb is not None and rq is not None else 0.0
        net = price + carry_part - bt.SPREAD.get(pair, bt.DEFAULT_SPREAD)
        norm = net / (self.vol[pair][i] * math.sqrt(j - i))
        return net, norm, b.dates[i]


def summarize(trades):
    if not trades:
        return {"n": 0}
    nets = [t[0] for t in trades]
    norms = [t[1] for t in trades]
    return {"n": len(trades), "mean_pct": 100 * st.mean(nets), "mean_norm": st.mean(norms),
            "t": st.mean(norms) / (st.pstdev(norms) / math.sqrt(len(norms))) if len(norms) > 2 else 0.0,
            "win": sum(x > 0 for x in nets) / len(nets)}


def random_baseline(pricer, trades_spec, reps=500, seed=7):
    """Mean vol-normalized result of random entry days, same pair/side/hold mix."""
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        res = []
        for pair, side, i, weeks in trades_spec:
            n = len(pricer.bars[pair].close)
            k = rng.randrange(61, n - 5 * weeks - 1)
            t = pricer.trade(pair, side, k, weeks)
            if t:
                res.append(t[1])
        means.append(st.mean(res))
    return means


# --------------------------------------------------------------- rules ---

def to_pair_side(pair: str, ccy_side: int) -> int:
    """ccy_side: +1 = long the foreign currency. Convert to long/short the pair."""
    return ccy_side if split_pair(pair)[1] == "USD" else -ccy_side


def events(cot, pricer, measure, rule, weeks, hi=0.9, lo=0.1):
    """Generate non-overlapping trades per pair for a rule.
    rule: 'fade' (bet against extreme positioning), 'follow' (with it),
          'momentum' (follow the 4-week change in positioning, when extreme)."""
    spec = []
    for code, (ccy, pair) in CONTRACTS.items():
        if pair not in pricer.bars:
            continue
        dates = pricer.bars[pair].dates
        busy_until = -1
        prev_state = 0
        for report, val, pr, chg in weekly_panel(cot[ccy], measure):
            if rule in ("fade", "follow"):
                state = 1 if pr >= hi else -1 if pr <= lo else 0
                fire = state and state != prev_state
                prev_state = state
                if not fire:
                    continue
                ccy_side = -state if rule == "fade" else state
            elif rule == "momentum":
                ccy_side = 1 if chg > 0 else -1
            else:
                raise ValueError(rule)
            i = entry_index(dates, report)
            if i is None or i <= busy_until or i < 61 or i + 5 * weeks >= len(dates):
                continue
            spec.append((pair, to_pair_side(pair, ccy_side), i, weeks))
            busy_until = i + 5 * weeks
    return spec


def evaluate(cot, pricer, measure, rule, weeks, cutoff):
    spec = events(cot, pricer, measure, rule, weeks)
    trades = [t for t in (pricer.trade(*s) for s in spec) if t]
    ins = [t for t in trades if t[2] < cutoff]
    oos = [t for t in trades if t[2] >= cutoff]
    base = random_baseline(pricer, spec, reps=300)
    allres = summarize(trades)
    p = sum(m >= allres["mean_norm"] for m in base) / len(base) if trades else 1.0
    return {"measure": measure, "rule": rule, "weeks": weeks, "all": allres,
            "in": summarize(ins), "out": summarize(oos),
            "random_mean_norm": st.mean(base), "p_random": p}


MEASURE_NAME = {"spec": "speculators (legacy)", "lev": "leveraged funds", "am": "asset managers"}


def fmt(r):
    def s(x):
        if not x["n"]:
            return "      -"
        return f"{x['n']:4d} {x['mean_pct']:+6.2f}% {x['mean_norm']:+5.2f}σ {x['win']:4.0%}"
    return (f"{MEASURE_NAME[r['measure']]:22s} {r['rule']:8s} {r['weeks']:2d}w | {s(r['all'])} | "
            f"{s(r['in'])} | {s(r['out'])} | rand {r['random_mean_norm']:+5.2f}σ p={r['p_random']:.2f}")


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    cot = load_cot(refresh="--refresh" in argv)
    pairs = [p for _, p in CONTRACTS.values()]
    with ThreadPoolExecutor(4) as ex:
        bars = dict(zip(pairs, ex.map(lambda p: bt.fetch_bars(p, "20y"), pairs)))
    rates, warnings = carry.load_rates(sorted({c for p in pairs for c in split_pair(p)}))
    for w in warnings:
        print("warning:", w)
    pricer = Pricer(bars, rates)
    all_dates = sorted({d for b in bars.values() for d in b.dates if d >= dt.date(2009, 6, 1)})
    cutoff = all_dates[int(len(all_dates) * 0.7)]
    print(f"Prices {min(b.dates[0] for b in bars.values())} to {max(b.dates[-1] for b in bars.values())}; "
          f"signals from mid-2009 (3-year warm-up). Out-of-sample from {cutoff}.")
    print("columns: trades, mean net % per trade, mean in vol units, win rate | in-sample | out-of-sample\n")
    results = []
    for measure in ("spec", "lev", "am"):
        for rule in ("fade", "follow", "momentum"):
            for weeks in ((1, 4) if rule == "momentum" else (4, 8, 13)):
                r = evaluate(cot, pricer, measure, rule, weeks, cutoff)
                results.append(r)
                print(fmt(r), flush=True)
    passed = [r for r in results if r["in"]["n"] >= 15 and r["out"]["n"] >= 10
              and r["in"]["mean_norm"] > 0.05 and r["out"]["mean_norm"] > 0.05 and r["p_random"] < 0.05]
    print(f"\n{len(passed)} of {len(results)} rules positive in both periods and beat random entries (p<0.05):")
    for r in passed:
        print("  " + fmt(r))
    return results


if __name__ == "__main__":
    main()
