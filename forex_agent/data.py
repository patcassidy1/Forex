"""Market data: Yahoo Finance chart API (hourly + daily), Frankfurter (ECB daily) as fallback."""

from __future__ import annotations

import bisect
import datetime as dt
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

USER_AGENT = "Mozilla/5.0 (compatible; forex-agent/1.0)"
YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
FRANKFURTER_HOSTS = ("api.frankfurter.app", "api.frankfurter.dev/v1")


class DataError(RuntimeError):
    pass


@dataclass
class PairData:
    """Price history for one pair.

    hourly: (unix_ts, close) where ts is when that close was known, oldest first.
    daily:  (date, close) completed-or-current daily closes, oldest first.
    """

    pair: str
    source: str
    hourly: list[tuple[int, float]]
    daily: list[tuple[dt.date, float]]
    tz: ZoneInfo = field(default_factory=lambda: ZoneInfo("UTC"))
    ranges: dict[dt.date, tuple[float, float]] = field(default_factory=dict)  # date -> (high, low)

    def price_at(self, ts: int) -> float | None:
        times = [t for t, _ in self.hourly]
        i = bisect.bisect_right(times, ts)
        return self.hourly[i - 1][1] if i else None

    def hourly_as_of(self, ts: int) -> list[float]:
        return [c for t, c in self.hourly if t <= ts]

    def daily_as_of(self, ts: int) -> list[float]:
        """Completed daily closes before ts's trading day, plus the price at ts
        as the (possibly partial) current day's close."""
        day = dt.datetime.fromtimestamp(ts, self.tz).date()
        closes = [c for d, c in self.daily if d < day]
        p = self.price_at(ts)
        if p is not None:
            closes.append(p)
        return closes

    def atr(self, ts: int, n: int = 14) -> float | None:
        """Average true range over the last n completed days before ts's day.
        Falls back to mean absolute close-to-close change when highs/lows are missing."""
        day = dt.datetime.fromtimestamp(ts, self.tz).date()
        bars = [(d, c) for d, c in self.daily if d < day]
        if len(bars) < n + 1:
            return None
        trs = []
        for (_, prev_c), (d, c) in zip(bars[-n - 1 : -1], bars[-n:]):
            if d in self.ranges:
                hi, lo = self.ranges[d]
                trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
            else:
                trs.append(abs(c - prev_c))
        return sum(trs) / len(trs)


def _get_json(url: str, timeout: float = 20, retries: int = 2) -> dict:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise DataError(f"{url}: {last}")


def split_pair(pair: str) -> tuple[str, str]:
    base, quote = pair.upper().replace("-", "/").split("/")
    return base, quote


def _yahoo_chart(symbol: str, range_: str, interval: str) -> dict:
    errors = []
    for host in YAHOO_HOSTS:
        url = f"https://{host}/v8/finance/chart/{symbol}?range={range_}&interval={interval}"
        try:
            data = _get_json(url)
            result = (data.get("chart") or {}).get("result")
            if result:
                return result[0]
            errors.append(f"{host}: {data.get('chart', {}).get('error')}")
        except DataError as e:
            errors.append(str(e))
    raise DataError(f"Yahoo {symbol}: {'; '.join(errors)}")


def _yahoo_series(result: dict, key: str = "close") -> list[tuple[int, float]]:
    ts = result.get("timestamp") or []
    values = ((result.get("indicators") or {}).get("quote") or [{}])[0].get(key) or []
    return [(t, v) for t, v in zip(ts, values) if v is not None and v > 0]


def fetch_yahoo(pair: str) -> PairData:
    base, quote = split_pair(pair)
    symbol = f"{base}{quote}=X"
    hourly_raw = _yahoo_chart(symbol, "60d", "1h")
    daily_raw = _yahoo_chart(symbol, "2y", "1d")

    meta = hourly_raw.get("meta", {})
    tz = ZoneInfo(meta.get("exchangeTimezoneName") or "UTC")
    market_time = meta.get("regularMarketTime")

    # A bar stamped T closes at T+1h; that is when its close is known.
    hourly = [(t + 3600, c) for t, c in _yahoo_series(hourly_raw)]
    if hourly and market_time:
        # The final bar is still forming: its close is the live price as of market_time.
        last_t, last_c = hourly[-1]
        prev_t = hourly[-2][0] if len(hourly) > 1 else 0
        hourly[-1] = (max(prev_t + 1, min(last_t, market_time)), last_c)

    daily: dict[dt.date, float] = {}
    for t, c in _yahoo_series(daily_raw):
        daily[dt.datetime.fromtimestamp(t, tz).date()] = c
    highs = dict(_yahoo_series(daily_raw, "high"))
    lows = dict(_yahoo_series(daily_raw, "low"))
    ranges = {
        dt.datetime.fromtimestamp(t, tz).date(): (highs[t], lows[t])
        for t in highs.keys() & lows.keys()
        if highs[t] >= lows[t]
    }
    if not hourly or len(daily) < 30:
        raise DataError(f"Yahoo {symbol}: insufficient data")
    return PairData(pair, "yahoo", hourly, sorted(daily.items()), tz, ranges)


def fetch_frankfurter(pair: str, days: int = 730) -> PairData:
    """Daily ECB reference rates only; no intraday data."""
    base, quote = split_pair(pair)
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    errors = []
    for host in FRANKFURTER_HOSTS:
        try:
            data = _get_json(f"https://{host}/{start}..?from={base}&to={quote}")
            rates = data.get("rates") or {}
            daily = sorted(
                (dt.date.fromisoformat(d), r[quote]) for d, r in rates.items() if quote in r
            )
            if len(daily) < 30:
                raise DataError("insufficient data")
            # Treat each fixing as known at 16:00 UTC (after the ECB publishes).
            hourly = [
                (int(dt.datetime.combine(d, dt.time(16), dt.timezone.utc).timestamp()), c)
                for d, c in daily
            ]
            return PairData(pair, "frankfurter", hourly, daily)
        except DataError as e:
            errors.append(f"{host}: {e}")
    raise DataError(f"Frankfurter {pair}: {'; '.join(errors)}")


def fetch_pair(pair: str) -> PairData:
    try:
        return fetch_yahoo(pair)
    except DataError as yahoo_err:
        try:
            return fetch_frankfurter(pair)
        except DataError as fx_err:
            raise DataError(f"{pair}: no data source worked ({yahoo_err}; {fx_err})") from fx_err
