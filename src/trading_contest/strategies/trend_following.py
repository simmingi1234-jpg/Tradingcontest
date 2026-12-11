from dataclasses import dataclass
from decimal import Decimal

from ..indicators import DecimalIndicators
from ..models import Decision, Side
from .base import StrategyContext


@dataclass(frozen=True)
class TrendFollowing:
    fast_period: int = 20
    slow_period: int = 50
    momentum_bars: int = 10
    entry_momentum: Decimal = Decimal("0.005")
    exit_momentum: Decimal = Decimal("-0.005")
    name = "trend_following"

    def __post_init__(self):
        if not (0 < self.fast_period < self.slow_period and self.momentum_bars > 0
                and self.exit_momentum < self.entry_momentum):
            raise ValueError("invalid trend settings")

    def decide(self, context: StrategyContext) -> Decision:
        candles = context.candles
        indicators = DecimalIndicators()
        fast = indicators.ema(candles, self.fast_period)
        slow = indicators.ema(candles, self.slow_period)
        if fast is None or slow is None or len(candles) <= self.momentum_bars:
            return context.decision(self.name, None, "EMA or momentum warming up")
        anchor = candles[-1 - self.momentum_bars].close
        if anchor is None or not anchor.is_finite() or anchor <= 0:
            return context.decision(self.name, None, "Momentum reference unavailable")
        momentum = candles[-1].close / anchor - 1
        details = f"fast EMA={fast:.4f}, slow EMA={slow:.4f}, momentum={momentum:.4%}"
        if not context.has_position and fast > slow and momentum >= self.entry_momentum:
            return context.decision(self.name, Side.BUY, f"Trend and momentum entry. {details}")
        if context.has_position and (fast <= slow or momentum <= self.exit_momentum):
            return context.decision(self.name, Side.SELL, f"Trend or momentum exit. {details}")
        return context.decision(self.name, None, f"No trend trigger. {details}")
