"""Alert rules.

Every rule describes a *state* (e.g. "RSI is oversold", "50-day SMA is above
the 200-day"). An alert fires only when the state changed between the start
of the check window and now, so a scheduled run every N hours with a window
of N hours reports each event once without needing to store anything.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from . import indicators as ind
from .data import PairData, split_pair


@dataclass
class Alert:
    pair: str
    category: str  # "conversion" | "trading"
    rule: str
    direction: str  # "bullish" / "bearish" for the pair's base currency, or "favorable"
    strength: int  # 1 (minor) .. 3 (strong)
    message: str
    plan: dict | None = None  # trade plan for trading alerts, see trade_plan()
    history: dict | None = None  # backtested track record of this setup on this pair

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- trading ---

DEFAULT_TRADING = {
    "sma_fast": 50,
    "sma_slow": 200,
    "ema_fast": 20,
    "ema_slow": 50,
    "rsi_period": 14,
    "rsi_overbought": 70,
    "rsi_oversold": 30,
    "bollinger_period": 20,
    "bollinger_k": 2.0,
    "breakout_days": 20,
    "big_move_z": 2.5,
    "stretch_extreme": 4.0,   # ATRs from the 50-day average -> alert (backtested)
    "stretch_watch": 3.5,     # heads-up level (minor)
    "big_week_z": 3.0,        # 5-day move vs 3-year normal 5-day swing -> fade it (backtested)
}


def stretch_state(daily: list[float], atr: float | None, p: dict) -> tuple[str | None, float | None]:
    avg = ind.sma(daily, 50)
    if avg is None or not atr or not daily:
        return None, None
    z = (daily[-1] - avg) / atr
    if z >= p["stretch_extreme"]:
        return "extreme_high", z
    if z <= -p["stretch_extreme"]:
        return "extreme_low", z
    if z >= p["stretch_watch"]:
        return "high", z
    if z <= -p["stretch_watch"]:
        return "low", z
    return None, z


def week_z(daily: list[float], lookback: int = 756) -> float | None:
    """5-day move in units of the normal 5-day swing (3-year daily std x sqrt(5))."""
    if len(daily) < lookback + 7:
        return None
    rets = ind.log_returns(daily[-lookback - 6 : -5])
    sd = ind.stdev(rets)
    if not sd:
        return None
    return math.log(daily[-1] / daily[-6]) / (sd * math.sqrt(5))


def trading_states(daily: list[float], hourly: list[float], p: dict) -> dict[str, str | None]:
    s: dict[str, str | None] = {}
    price = daily[-1] if daily else None

    fast, slow = ind.sma(daily, p["sma_fast"]), ind.sma(daily, p["sma_slow"])
    s["sma_cross"] = None if fast is None or slow is None else ("bull" if fast > slow else "bear")

    efast, eslow = ind.ema(hourly, p["ema_fast"]), ind.ema(hourly, p["ema_slow"])
    s["ema_cross"] = None if efast is None or eslow is None else ("bull" if efast > eslow else "bear")

    r = ind.rsi(daily, p["rsi_period"])
    s["rsi"] = (
        "oversold" if r is not None and r <= p["rsi_oversold"]
        else "overbought" if r is not None and r >= p["rsi_overbought"]
        else None
    )

    bands = ind.bollinger(daily, p["bollinger_period"], p["bollinger_k"])
    s["bollinger"] = (
        None if bands is None or price is None
        else "below" if price < bands[0]
        else "above" if price > bands[2]
        else None
    )

    n = p["breakout_days"]
    if len(daily) > n:
        prior = daily[-n - 1 : -1]
        s["breakout"] = "up" if price > max(prior) else "down" if price < min(prior) else None
    else:
        s["breakout"] = None
    return s


def trend_bias(daily: list[float], hourly: list[float], p: dict) -> tuple[int, int]:
    """(score, max) where positive score = uptrend in the base currency."""
    price = daily[-1] if daily else None
    checks = []
    fast, slow = ind.sma(daily, p["sma_fast"]), ind.sma(daily, p["sma_slow"])
    if price is not None and slow is not None:
        checks.append(price > slow)
    if price is not None and fast is not None:
        checks.append(price > fast)
    if fast is not None and slow is not None:
        checks.append(fast > slow)
    efast, eslow = ind.ema(hourly, p["ema_fast"]), ind.ema(hourly, p["ema_slow"])
    if efast is not None and eslow is not None:
        checks.append(efast > eslow)
    return sum(1 if c else -1 for c in checks), len(checks)


_CROSS_RULES = {"sma_cross", "ema_cross"}


def _describe(rule: str, state: str, p: dict) -> tuple[str, str, int]:
    """(direction, message, base strength) for a newly entered state."""
    if rule == "sma_cross":
        if state == "bull":
            return "bullish", f"Golden cross: {p['sma_fast']}-day SMA moved above the {p['sma_slow']}-day", 2
        return "bearish", f"Death cross: {p['sma_fast']}-day SMA moved below the {p['sma_slow']}-day", 2
    if rule == "ema_cross":
        word = "above" if state == "bull" else "below"
        return ("bullish" if state == "bull" else "bearish"), (
            f"Hourly {p['ema_fast']}-EMA crossed {word} the {p['ema_slow']}-EMA (short-term momentum shift)"
        ), 1
    if rule == "rsi":
        if state == "oversold":
            return "bullish", f"Daily RSI fell to oversold (<= {p['rsi_oversold']}); bounce potential", 1
        return "bearish", f"Daily RSI rose to overbought (>= {p['rsi_overbought']}); pullback potential", 1
    if rule == "bollinger":
        if state == "below":
            return "bullish", "Closed below the lower Bollinger band (stretched to the downside; mean-reversion setup)", 1
        return "bearish", "Closed above the upper Bollinger band (stretched to the upside; mean-reversion setup)", 1
    if rule == "breakout":
        if state == "up":
            return "bullish", f"Broke above the {p['breakout_days']}-day high (breakout)", 2
        return "bearish", f"Broke below the {p['breakout_days']}-day low (breakdown)", 2
    raise ValueError(rule)


def trading_alerts(data: PairData, now: int, window_s: int, params: dict | None = None) -> list[Alert]:
    p = {**DEFAULT_TRADING, **(params or {})}
    then = now - window_s
    d_now, h_now = data.daily_as_of(now), data.hourly_as_of(now)
    d_then, h_then = data.daily_as_of(then), data.hourly_as_of(then)
    if len(d_now) < 2:
        return []
    s_now, s_then = trading_states(d_now, h_now, p), trading_states(d_then, h_then, p)
    bias, _ = trend_bias(d_now, h_now, p)

    alerts = []
    for rule, state in s_now.items():
        prev = s_then.get(rule)
        if state is None or state == prev:
            continue
        if rule in _CROSS_RULES and prev is None:
            continue  # not enough history at window start to know it was a cross
        direction, msg, strength = _describe(rule, state, p)
        aligned = (direction == "bullish" and bias > 0) or (direction == "bearish" and bias < 0)
        if aligned:
            strength += 1
            msg += "; aligned with the broader trend"
        alerts.append(Alert(data.pair, "trading", rule, direction, min(strength, 3), msg))

    # Price unusually far from its 50-day average ("out of whack").
    atr_now, atr_then = data.atr(now), data.atr(then)
    (st_now, z), (st_then, _) = stretch_state(d_now, atr_now, p), stretch_state(d_then, atr_then, p)
    rank = {None: 0, "high": 1, "low": 1, "extreme_high": 2, "extreme_low": 2}
    if st_now and rank[st_now] > rank[st_then]:
        high = st_now.endswith("high")
        avg = ind.sma(d_now, 50)
        extreme = st_now.startswith("extreme")
        word = "unusually HIGH" if high else "unusually LOW"
        msg = (f"{word}: {abs(z):.1f}x its normal daily range {'above' if high else 'below'} its 50-day average "
               f"({avg:.5g}); {'sell' if high else 'buy'} back toward the average"
               + ("" if extreme else " (watch level, not yet extreme)"))
        alerts.append(Alert(data.pair, "trading", "stretched", "bearish" if high else "bullish",
                            3 if extreme else 1, msg))

    # Unusually big week: fade a 5-day move of >= 3x its normal 5-day swing.
    zw_now, zw_then = week_z(d_now), week_z(d_then)
    if zw_now is not None and abs(zw_now) >= p["big_week_z"] and not (
            zw_then is not None and abs(zw_then) >= p["big_week_z"] and zw_then * zw_now > 0):
        up = zw_now > 0
        move = (d_now[-1] / d_now[-6] - 1) * 100
        alerts.append(Alert(
            data.pair, "trading", "big_week", "bearish" if up else "bullish", 3,
            f"BIG WEEK: {move:+.2f}% in 5 days ({abs(zw_now):.1f}x its normal 5-day swing); "
            f"{'sell' if up else 'buy'} to fade it, hold 5 trading days",
        ))

    # Unusually large move inside the window, relative to recent hourly volatility.
    p_now, p_then = data.price_at(now), data.price_at(then)
    rets = ind.log_returns(h_now[-24 * 30 :])
    sd = ind.stdev(rets)
    if p_now and p_then and sd and data.source == "yahoo":
        hours = max(window_s / 3600, 1)
        move = math.log(p_now / p_then)
        z = move / (sd * math.sqrt(hours))
        if abs(z) >= p["big_move_z"]:
            direction = "bullish" if move > 0 else "bearish"
            alerts.append(Alert(
                data.pair, "trading", "big_move", direction, 2 if abs(z) < 4 else 3,
                f"Unusual move: {move * 100:+.2f}% in {hours:g}h ({abs(z):.1f}x normal volatility)",
            ))
    return alerts


# ------------------------------------------------------------- conversion ---

def effective_series(pair: str, have: str, want: str, closes: list[float]) -> list[float]:
    """Convert pair closes into 'units of `want` received per 1 unit of `have`'."""
    base, quote = split_pair(pair)
    if (base, quote) == (have, want):
        return list(closes)
    if (base, quote) == (want, have):
        return [1 / c for c in closes]
    raise ValueError(f"{pair} does not convert {have} -> {want}")


def conversion_states(eff: list[float], cfg: dict) -> dict[str, str | None]:
    s: dict[str, str | None] = {}
    if not eff:
        return s
    price = eff[-1]
    target = cfg.get("target")
    s["target"] = "hit" if target is not None and price >= target else None

    lookback = cfg.get("lookback_days", 90)
    history = eff[-lookback - 1 : -1]
    if len(history) >= min(lookback, 20):
        rank = ind.percentile_rank(history, price)
        if price > max(history):
            s["range"] = "best"
        elif rank is not None and rank >= 100 - cfg.get("favorable_percentile", 10):
            s["range"] = "favorable"
        else:
            s["range"] = None
    return s


def conversion_alerts(data: PairData, cfg: dict, now: int, window_s: int) -> list[Alert]:
    have, want = cfg["have"].upper(), cfg["want"].upper()
    name = cfg.get("name") or f"{have} -> {want}"
    lookback = cfg.get("lookback_days", 90)
    then = now - window_s
    eff_now = effective_series(data.pair, have, want, data.daily_as_of(now))
    eff_then = effective_series(data.pair, have, want, data.daily_as_of(then))
    s_now, s_then = conversion_states(eff_now, cfg), conversion_states(eff_then, cfg)
    if not eff_now:
        return []
    rate = eff_now[-1]
    rate_txt = f"1 {have} = {rate:.4f} {want}"

    alerts = []
    if s_now.get("target") and not s_then.get("target"):
        alerts.append(Alert(data.pair, "conversion", "target", "favorable", 3,
                            f"{name}: target reached ({rate_txt}, target {cfg['target']})"))
    rng_now, rng_then = s_now.get("range"), s_then.get("range")
    if rng_now == "best" and rng_then != "best":
        alerts.append(Alert(data.pair, "conversion", "range", "favorable", 3,
                            f"{name}: best rate in {lookback} days ({rate_txt})"))
    elif rng_now == "favorable" and rng_then is None:
        pct = cfg.get("favorable_percentile", 10)
        alerts.append(Alert(data.pair, "conversion", "range", "favorable", 2,
                            f"{name}: rate is in the best {pct}% of the last {lookback} days ({rate_txt})"))
    return alerts


def conversion_snapshot(data: PairData, cfg: dict, now: int) -> dict:
    have, want = cfg["have"].upper(), cfg["want"].upper()
    eff = effective_series(data.pair, have, want, data.daily_as_of(now))
    lookback = cfg.get("lookback_days", 90)
    history = eff[-lookback - 1 : -1]
    return {
        "name": cfg.get("name") or f"{have} -> {want}",
        "rate": eff[-1] if eff else None,
        "percentile": ind.percentile_rank(history, eff[-1]) if eff and history else None,
        "lookback_low": min(history) if history else None,
        "lookback_high": max(history) if history else None,
        "target": cfg.get("target"),
        "have": have,
        "want": want,
    }


# ------------------------------------------------------------- trade plan ---

DEFAULT_PLAN = {
    "atr_period": 14,
    "stop_atr": 1.5,      # stop-loss distance in multiples of the daily ATR
    "reward_risk": 2.0,   # take-profit distance as a multiple of the stop distance
    "account_currency": "USD",
    # Optional position sizing: set both to get a suggested trade size.
    "account_size": None,
    "risk_percent": None,
    "risk_amount": None,  # or a fixed amount (account currency) to lose if the stop is hit
}


def pip_size(pair: str) -> float:
    # JPY and HUF are quoted to 2-3 decimals, so a pip is 0.01; others 0.0001.
    return 0.01 if split_pair(pair)[1] in ("JPY", "HUF") else 0.0001


def to_account_ccy(amount: float, ccy: str, account: str, prices: dict[str, float]) -> float | None:
    """Convert `amount` of `ccy` into the account currency using available pair prices."""
    if ccy == account:
        return amount
    if (p := prices.get(f"{ccy}/{account}")):
        return amount * p
    if (p := prices.get(f"{account}/{ccy}")):
        return amount / p
    return None


def trade_plan(pair: str, direction: str, price: float, atr: float | None,
               cfg: dict | None = None, prices: dict[str, float] | None = None) -> dict | None:
    """Entry/stop/target for a directional idea, sized to the account if configured."""
    c = {**DEFAULT_PLAN, **(cfg or {})}
    if not atr or not price or direction not in ("bullish", "bearish"):
        return None
    side = "buy" if direction == "bullish" else "sell"
    sign = 1 if side == "buy" else -1
    stop_dist = c["stop_atr"] * atr
    pip = pip_size(pair)
    plan = {
        "side": side,
        "entry": price,
        "stop": price - sign * stop_dist,
        "target": price + sign * stop_dist * c["reward_risk"],
        "stop_pips": round(stop_dist / pip),
        "target_pips": round(stop_dist * c["reward_risk"] / pip),
        "digits": 3 if pip == 0.01 else 5,
    }
    risk = c["risk_amount"] or (c["account_size"] * c["risk_percent"] / 100
                                if c["account_size"] and c["risk_percent"] else None)
    if risk:
        quote = split_pair(pair)[1]
        loss_per_unit = to_account_ccy(stop_dist, quote, c["account_currency"].upper(), prices or {})
        if loss_per_unit:
            units = int(risk / loss_per_unit // 1000 * 1000)  # forex.com trades in 1,000-unit steps
            plan["units"] = units
            plan["lots"] = units / 100_000
            plan["risk_amount"] = risk
            plan["min_lot_risk"] = 1000 * loss_per_unit       # risk of the 1,000-unit minimum
    return plan
