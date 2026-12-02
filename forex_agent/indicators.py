"""Small, dependency-free technical indicators.

Every function takes a plain list of floats (oldest first) and returns the
value for the most recent point, or None when there is not enough history.
"""

from __future__ import annotations

import math
from typing import Sequence


def sma(values: Sequence[float], n: int) -> float | None:
    if n <= 0 or len(values) < n:
        return None
    return sum(values[-n:]) / n


def ema(values: Sequence[float], n: int) -> float | None:
    """Exponential moving average seeded with the SMA of the first n values."""
    if n <= 0 or len(values) < n:
        return None
    k = 2 / (n + 1)
    current = sum(values[:n]) / n
    for v in values[n:]:
        current = v * k + current * (1 - k)
    return current


def rsi(values: Sequence[float], n: int = 14) -> float | None:
    """Wilder's RSI."""
    if len(values) < n + 1:
        return None
    gains = losses = 0.0
    for prev, cur in zip(values[:n], values[1 : n + 1]):
        change = cur - prev
        gains += max(change, 0.0)
        losses += max(-change, 0.0)
    avg_gain, avg_loss = gains / n, losses / n
    for prev, cur in zip(values[n:-1], values[n + 1 :]):
        change = cur - prev
        avg_gain = (avg_gain * (n - 1) + max(change, 0.0)) / n
        avg_loss = (avg_loss * (n - 1) + max(-change, 0.0)) / n
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def stdev(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def bollinger(values: Sequence[float], n: int = 20, k: float = 2.0):
    """Return (lower, middle, upper) bands, or None."""
    if len(values) < n:
        return None
    window = values[-n:]
    mid = sum(window) / n
    sd = stdev(window)
    if sd is None:
        return None
    return mid - k * sd, mid, mid + k * sd


def percentile_rank(history: Sequence[float], value: float) -> float | None:
    """Share of `history` (0-100) that is at or below `value`."""
    if not history:
        return None
    return 100.0 * sum(1 for h in history if h <= value) / len(history)


def log_returns(values: Sequence[float]) -> list[float]:
    return [math.log(b / a) for a, b in zip(values, values[1:]) if a > 0 and b > 0]
