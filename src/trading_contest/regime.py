"""ATR-normalized classification of completed candles."""
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from itertools import pairwise
from statistics import median
from typing import Protocol

from .indicators import DecimalIndicators, log_price_regression, log_return, return_volatility
from .models import Candle


class Regime(StrEnum):
    BULL = "bull"
    BEAR = "bear"
    SIDEWAYS = "sideways"
    UNKNOWN = "unknown"


class MarketState(StrEnum):
    BULL_HIGH = "bull_high"
    BULL_LOW = "bull_low"
    BEAR_HIGH = "bear_high"
    BEAR_LOW = "bear_low"
    SIDEWAYS_HIGH = "sideways_high"
    SIDEWAYS_LOW = "sideways_low"
    UNKNOWN = "unknown"


class RegimeClassifier(Protocol):
    def classify(self, candles: Sequence[Candle]) -> Regime | MarketState | None: ...


@dataclass(frozen=True)
class RegimeConfig:
    fast_period: int = 20
    slow_period: int = 50
    slope_bars: int = 5
    atr_period: int = 14
    gap_atr: Decimal = Decimal("0.5")
    slope_atr: Decimal = Decimal("0.10")

    def __post_init__(self):
        if not (0 < self.fast_period < self.slow_period and self.slope_bars > 0
                and self.atr_period > 0 and self.gap_atr > 0 and self.slope_atr > 0):
            raise ValueError("invalid regime settings")


class EmaAtrClassifier:
    def __init__(self, config: RegimeConfig = RegimeConfig()):
        self.config = config
        self.indicators = DecimalIndicators()

    def classify(self, candles: Sequence[Candle]) -> Regime:
        c = self.config
        if len(candles) < max(c.slow_period, c.fast_period + c.slope_bars, c.atr_period):
            return Regime.UNKNOWN
        if any(bar.close is None or not bar.close.is_finite()
               for bar in candles[-c.slope_bars - 1:]):
            return Regime.UNKNOWN
        fast = self.indicators.ema(candles, c.fast_period)
        slow = self.indicators.ema(candles, c.slow_period)
        earlier = self.indicators.ema(candles[:-c.slope_bars], c.fast_period)
        atr = self.indicators.atr(candles, c.atr_period)
        if fast is None or slow is None or earlier is None or atr is None:
            return Regime.UNKNOWN
        if atr == 0:
            return Regime.SIDEWAYS
        gap = fast - slow
        slope = (fast - earlier) / c.slope_bars
        if gap >= c.gap_atr * atr and slope >= c.slope_atr * atr:
            return Regime.BULL
        if gap <= -c.gap_atr * atr and slope <= -c.slope_atr * atr:
            return Regime.BEAR
        return Regime.SIDEWAYS


@dataclass(frozen=True)
class MarketStateConfig:
    fast_period: int = 20
    slow_period: int = 50
    regression_period: int = 20
    min_slope: Decimal = Decimal("0.0005")
    min_r_squared: Decimal = Decimal("0.55")
    volatility_period: int = 20
    atr_period: int = 14
    baseline_bars: int = 40
    high_multiplier: Decimal = Decimal("1.25")

    def __post_init__(self):
        if not (0 < self.fast_period < self.slow_period
                and min(self.regression_period, self.volatility_period, self.baseline_bars) >= 2
                and self.atr_period > 0 and self.min_slope > 0
                and 0 <= self.min_r_squared <= 1 and self.high_multiplier >= 1):
            raise ValueError("invalid six-state classifier settings")


class SixStateClassifier:
    """Classify the latest completed bar against a strictly earlier baseline."""

    def __init__(self, config: MarketStateConfig = MarketStateConfig()):
        self.config = config
        self.indicators = DecimalIndicators()

    def classify(self, candles: Sequence[Candle]) -> MarketState:
        c = self.config
        length = len(candles)
        start = length - c.baseline_bars - 1
        if length < max(c.slow_period, c.regression_period,
                        c.baseline_bars + max(c.volatility_period + 1, c.atr_period)):
            return MarketState.UNKNOWN
        tail = candles[start - c.volatility_period:]
        returns = [log_return(b.close, a.close) for a, b in pairwise(tail)]
        volatilities = [
            return_volatility(returns[i:i + c.volatility_period])
            for i in range(c.baseline_bars + 1)
        ]
        atr_ratios = [
            atr / bar.close
            if atr is not None and bar.close is not None and bar.close.is_finite()
            and bar.close > 0 else None
            for bar, atr in zip(candles[start:], self.indicators.atr_tail(candles, c.atr_period, start))
        ]
        if None in volatilities or None in atr_ratios:
            return MarketState.UNKNOWN
        high = (
            volatilities[-1] > c.high_multiplier * median(volatilities[:-1])
            or atr_ratios[-1] > c.high_multiplier * median(atr_ratios[:-1])
        )
        fit = log_price_regression(candles, c.regression_period)
        fast = self.indicators.ema(candles, c.fast_period)
        slow = self.indicators.ema(candles, c.slow_period)
        if fit is None or fast is None or slow is None:
            return MarketState.UNKNOWN
        if fit.r_squared >= c.min_r_squared:
            if fit.slope >= c.min_slope and fast > slow:
                return MarketState.BULL_HIGH if high else MarketState.BULL_LOW
            if fit.slope <= -c.min_slope and fast < slow:
                return MarketState.BEAR_HIGH if high else MarketState.BEAR_LOW
        return MarketState.SIDEWAYS_HIGH if high else MarketState.SIDEWAYS_LOW
