"""Causal indicators over a chronological series of completed candles."""
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import islice
from typing import Protocol

from .candle_history import CandleHistory
from .models import Candle


class Indicators(Protocol):
    def ema(self, candles: Sequence[Candle], period: int) -> Decimal | None: ...
    def rsi(self, candles: Sequence[Candle], period: int) -> Decimal | None: ...
    def atr(self, candles: Sequence[Candle], period: int) -> Decimal | None: ...


def _valid(value: Decimal | None) -> bool:
    return value is not None and value.is_finite()


def _smooth(values: Sequence[Decimal], period: int, alpha: Decimal) -> Decimal:
    result = sum(values[:period]) / period
    for value in values[period:]:
        result += alpha * (value - result)
    return result


def _rolling(values, period: int, alpha: Decimal):
    seed, count, level = Decimal(0), 0, None
    for value in values:
        if not _valid(value):
            seed, count, level = Decimal(0), 0, None
        elif level is not None:
            level += alpha * (value - level)
        else:
            seed += value
            count += 1
            if count == period:
                level = seed / period
        yield level


def _changes(candles, sign):
    previous = None
    for bar in candles:
        close = bar.close if _valid(bar.close) else None
        yield max((close - previous) * sign, Decimal(0)) if (
            close is not None and previous is not None
        ) else None
        previous = close


class DecimalIndicators:
    """Missing/nonfinite inputs reset the warm-up. Volume is unused."""

    def ema(self, candles: Sequence[Candle], period: int = 20) -> Decimal | None:
        if period < 1:
            raise ValueError("period must be positive")
        if isinstance(candles, CandleHistory) and candles:
            return candles.series(("ema", period), lambda bars: _rolling(
                (bar.close for bar in bars), period, Decimal(2) / (period + 1)
            ))[len(candles) - 1]
        closes = []
        for candle in reversed(candles):
            if not _valid(candle.close):
                break
            closes.append(candle.close)
        if len(closes) < period:
            return None
        return _smooth(closes[::-1], period, Decimal(2) / (period + 1))

    def rsi(self, candles: Sequence[Candle], period: int = 14) -> Decimal | None:
        if period < 1:
            raise ValueError("period must be positive")
        if isinstance(candles, CandleHistory) and candles:
            gain, loss = (candles.series(("rsi", period, sign), lambda bars: _rolling(
                _changes(bars, sign), period, Decimal(1) / period
            ))[len(candles) - 1] for sign in (1, -1))
            return None if gain is None else self._rsi_value(gain, loss)
        closes = []
        for candle in reversed(candles):
            if not _valid(candle.close):
                break
            closes.append(candle.close)
        closes.reverse()
        if len(closes) <= period:
            return None
        changes = [current - prior for prior, current in zip(closes, closes[1:])]
        alpha = Decimal(1) / period
        gain = _smooth([max(change, Decimal(0)) for change in changes], period, alpha)
        loss = _smooth([max(-change, Decimal(0)) for change in changes], period, alpha)
        return self._rsi_value(gain, loss)

    @staticmethod
    def _rsi_value(gain, loss):
        if gain + loss == 0:
            return Decimal(50)
        return 100 * gain / (gain + loss)

    def atr(self, candles: Sequence[Candle], period: int = 14) -> Decimal | None:
        if isinstance(candles, CandleHistory) and candles:
            return self._cached_atr(candles, period)[len(candles) - 1]
        result = None
        for result in self.atr_series(candles, period):
            pass
        return result

    def atr_series(
        self, candles: Sequence[Candle], period: int = 14
    ) -> Iterator[Decimal | None]:
        if period < 1:
            raise ValueError("period must be positive")
        if isinstance(candles, CandleHistory):
            yield from islice(self._cached_atr(candles, period), len(candles))
            return
        seed = Decimal(0)
        count = 0
        result = None
        alpha = Decimal(1) / period
        previous_close = None
        for candle in candles:
            if not all(_valid(value) for value in (candle.high, candle.low, candle.close)):
                seed = Decimal(0)
                count = 0
                result = None
                previous_close = None
                yield None
                continue
            true_range = candle.high - candle.low
            if previous_close is not None:
                true_range = max(
                    true_range, abs(candle.high - previous_close),
                    abs(candle.low - previous_close),
                )
            if result is None:
                seed += true_range
                count += 1
                if count == period:
                    result = seed / period
            else:
                result += alpha * (true_range - result)
            previous_close = candle.close
            yield result

    def _cached_atr(self, candles, period):
        if period < 1:
            raise ValueError("period must be positive")
        return candles.series(("atr", period), lambda bars: self.atr_series(bars, period))

    def atr_tail(self, candles, period, start):
        if isinstance(candles, CandleHistory):
            return iter(self._cached_atr(candles, period)[start:len(candles)])
        return islice(self.atr_series(candles, period), start, None)


@dataclass(frozen=True, slots=True)
class Envelope:
    lower: Decimal
    center: Decimal
    upper: Decimal


@dataclass(frozen=True, slots=True)
class LogPriceRegression:
    slope: Decimal
    r_squared: Decimal


def envelope(
    candles: Sequence[Candle], period: int = 20, width: Decimal = Decimal("0.02")
) -> Envelope | None:
    """SMA of the last complete window with symmetric percentage bands."""
    if period < 1 or not Decimal(0) <= width < 1:
        raise ValueError("invalid envelope settings")
    window = candles[-period:]
    if len(window) != period or any(not _valid(bar.close) or bar.close <= 0 for bar in window):
        return None
    center = sum(bar.close for bar in window) / period
    return Envelope(center * (1 - width), center, center * (1 + width))


def log_return(close: Decimal | None, previous: Decimal | None) -> Decimal | None:
    if not _valid(close) or not _valid(previous) or close <= 0 or previous <= 0:
        return None
    return (close / previous).ln()


def moving_volatility(candles: Sequence[Candle], period: int = 20) -> Decimal | None:
    """Population standard deviation of unannualized, consecutive log returns."""
    if period < 2:
        raise ValueError("volatility needs at least two returns")
    window = candles[-period - 1:]
    if len(window) != period + 1:
        return None
    returns = [log_return(b.close, a.close) for a, b in zip(window, window[1:])]
    return return_volatility(returns)


def return_volatility(returns: Sequence[Decimal | None]) -> Decimal | None:
    """Population standard deviation of an already computed return window."""
    if any(value is None for value in returns):
        return None
    period = len(returns)
    if period < 2:
        return None
    mean = sum(returns) / period
    return (sum((value - mean) ** 2 for value in returns) / period).sqrt()


def log_price_regression(
    candles: Sequence[Candle], period: int = 20
) -> LogPriceRegression | None:
    """OLS with an intercept over candle indices and the log of each close."""
    if period < 2:
        raise ValueError("regression needs at least two candles")
    window = candles[-period:]
    if len(window) != period or any(not _valid(bar.close) or bar.close <= 0 for bar in window):
        return None
    logs = [bar.close.ln() for bar in window]
    x_mean = Decimal(period - 1) / 2
    y_mean = sum(logs) / period
    x_var = sum((i - x_mean) ** 2 for i in range(period))
    y_var = sum((value - y_mean) ** 2 for value in logs)
    if all(value == logs[0] for value in logs):
        return LogPriceRegression(Decimal(0), Decimal(0))
    covariance = sum((i - x_mean) * (value - y_mean) for i, value in enumerate(logs))
    return LogPriceRegression(covariance / x_var, min(Decimal(1), covariance ** 2 / (x_var * y_var)))
