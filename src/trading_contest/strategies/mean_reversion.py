from dataclasses import dataclass
from decimal import Decimal

from ..indicators import DecimalIndicators
from ..models import Decision, Side
from .base import StrategyContext


@dataclass(frozen=True)
class MeanReversion:
    period: int = 14
    entry_rsi: Decimal = Decimal(30)
    exit_rsi: Decimal = Decimal(55)
    name = "mean_reversion"

    def __post_init__(self):
        if not (self.period > 0 and 0 <= self.entry_rsi < self.exit_rsi <= 100):
            raise ValueError("invalid RSI settings")

    def decide(self, context: StrategyContext) -> Decision:
        rsi = DecimalIndicators().rsi(context.candles, self.period)
        if rsi is None:
            return context.decision(self.name, None, "RSI warming up")
        if not context.has_position and rsi <= self.entry_rsi:
            return context.decision(self.name, Side.BUY, f"Oversold entry. RSI={rsi:.2f}")
        if context.has_position and rsi >= self.exit_rsi:
            return context.decision(self.name, Side.SELL, f"Mean reversion exit. RSI={rsi:.2f}")
        return context.decision(self.name, None, f"No RSI trigger. RSI={rsi:.2f}")
